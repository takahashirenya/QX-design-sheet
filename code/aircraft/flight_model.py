"""飛行シミュレータ用の係数（全機解析シートの NLFS 欄、PLANE.txt、シム用シート）。

全機計算を迎角・高度・速度の格子で行い、Cx, Cz, Cm を多項式
Σ c[l,m,n]・V^l・α^m・h^n で近似する。V [m/s]、α [deg]、h [m]。
軸は機体軸で、x 前方、z 下方が正。
"""

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial

import numpy as np
from threadpoolctl import threadpool_limits

from aircraft.performance import evaluate_plane

DEGREES = (1, 6, 5)  # V, α, h の最大次数
GRID_ALPHAS = tuple(float(a) for a in range(-10, 21))
GRID_HEIGHTS = tuple(0.1 * 1.18**j for j in range(31))
GRID_SPEEDS = tuple(5.0 + k / 3.0 for k in range(31))


@dataclass(frozen=True)
class ForcePolynomial:
    """係数は行が Cx, Cz, Cm、列が (l, m, n) を n から順に進めた並び。"""

    coefficients: np.ndarray
    degrees: tuple = DEGREES

    def evaluate(self, airspeed, alpha, height):
        """(Cx, Cz, Cm) を返す。"""
        return self.coefficients @ _terms(airspeed, alpha, height, self.degrees)


def _terms(airspeed, alpha, height, degrees):
    l_max, m_max, n_max = degrees
    return np.array(
        [
            airspeed**l * alpha**m * height**n
            for l in range(l_max + 1)
            for m in range(m_max + 1)
            for n in range(n_max + 1)
        ]
    )


def _forces_at_alpha(model, state, heights, speeds, alpha):
    cos, sin = math.cos(math.radians(alpha)), math.sin(math.radians(alpha))
    rows = []
    # 行列計算が中でさらに並列化すると、プロセスどうしがCPUを取り合って大幅に遅くなる
    with threadpool_limits(limits=1):
        for height in heights:
            for speed in speeds:
                now = replace(state, alpha=alpha, height=height, airspeed=speed)
                p = evaluate_plane(model, now, linear=True)
                cx = -p.cd * cos + p.cl * sin
                cz = -p.cl * cos - p.cd * sin
                rows.append((speed, alpha, height, cx, cz, p.cm_cg))
    return rows


def sample_forces(
    model,
    state,
    alphas=GRID_ALPHAS,
    heights=GRID_HEIGHTS,
    speeds=GRID_SPEEDS,
    workers=None,
):
    """格子点ごとの [V, α, h, Cx, Cz, Cm]。速度、高度、迎角の順に速く変わる。

    既定の格子は29,791点ある。workers 個のプロセスで迎角ごとに分担する（省略すると
    CPUの数）。workers=1 では、プロセスを増やさずに順に計算する。
    """
    work = partial(_forces_at_alpha, model, state, heights, speeds)
    if workers == 1:
        blocks = [work(alpha) for alpha in alphas]
    else:
        with ProcessPoolExecutor(workers) as pool:
            blocks = list(pool.map(work, alphas))
    return np.array([row for block in blocks for row in block])


def fit_forces(samples, degrees=DEGREES, shift_target=True):
    """最小二乗法で ForcePolynomial を求める。

    VBA「全機解析_NLFS6」は、i 番目の条件に i+1 番目の結果を対応させている（最後の点の
    結果は0）。Excelと同じ係数にするため既定ではそのまま再現する。正しい対応で近似する
    ときは shift_target=False とする。
    """
    speed, alpha, height = samples[:, :3].T
    targets = samples[:, 3:]
    if shift_target:
        targets = np.vstack([targets[1:], np.zeros((1, 3))])
    terms = _terms(speed, alpha, height, degrees).T
    # 項の大きさが桁違いなので、列ごとに正規化してから解く
    scale = np.linalg.norm(terms, axis=0)
    solution, *_ = np.linalg.lstsq(terms / scale, targets, rcond=None)
    return ForcePolynomial((solution / scale[:, None]).T, degrees)


def plane_rows(polynomial, aircraft, wing, config, state, cg_shift_moment):
    """非線形シミュレータ NLFS に渡す値を、PLANE.txt の行ごとに並べる。

    aircraft: whole_aircraft.evaluate の結果、wing: 主翼の代表値、
    cg_shift_moment: 重心移動量に対する Cm の微係数 Cmδh [-]。
    """
    a, c = aircraft, config
    return [
        (state.density, c.gravity),
        (a.mass,),
        (wing.area, wing.span, wing.mac),
        (c.ixx, c.iyy, c.izz, c.ixz),
        polynomial.degrees,
        *polynomial.coefficients,
        (a.cy_beta, a.cy_rudder),
        (a.roll_beta, a.roll_p, a.roll_r, a.roll_rudder),
        (a.cm_q, a.cm_alpha_dot, a.cm_elevator, cg_shift_moment),
        (a.yaw_beta, a.yaw_p, a.yaw_r, a.yaw_rudder),
    ]


def plane_text(rows):
    """plane_rows の結果を PLANE.txt の形にする。

    1行は、値をタブで区切り、足りない列を0で埋めたもの。
    """
    columns = 18
    lines = []
    for row in rows:
        values = [float(v) for v in row]
        # 係数の行だけは、係数の数 + 1 列になる
        width = max(columns, len(values) + 1)
        values += [0.0] * (width - len(values))
        lines.append("\t".join(f"{v:.10f}" for v in values))
    return "\n".join(lines) + "\n"


def simulator_parameters(
    name,
    aircraft,
    wing,
    tail,
    config,
    state,
    cg,
    max_cl,
    pilot_neutral,
    span_efficiency=0.98,
    downwash=0.0,
    max_elevator=10.0,
    elevator_effectiveness=1.0,
    max_rudder=10.0,
    ground_effect_min=0.293,
):
    """操縦シミュレータへ渡す「シム用」シートの (名前, 値) の並び。

    cg: 重心位置 (x, y, z) [m]。シミュレータの軸は y 上向きなので、it_y に Izz、
    it_z に Iyy が入る。
    pilot_neutral: パイロットの重心位置 [m]（機体前方が正）。
    既定値のある引数は、シートに直接入力されている値。
    """
    a, c = aircraft, config
    neutral = c.wing_ac + tail.lift_slope / wing.lift_slope * a.tail_volume * (
        1.0 - a.downwash_slope
    ) * (c.tail_efficiency)
    return [
        (name, 0.0),
        ("mass", a.mass),
        ("CoM_x", cg[0]),
        ("CoM_y", cg[1]),
        ("CoM_z", cg[2]),
        ("it_x", c.ixx),
        ("it_y", c.izz),
        ("it_z", c.iyy),
        ("it_r", c.ixz),
        ("Airspeed0", state.airspeed),
        ("alpha0", state.alpha),
        ("CDp0", a.cdp),
        ("Cmw0", wing.cm_ac),
        ("CLMAX", max_cl),
        ("Sw", wing.area),
        ("bw", wing.span),
        ("cMAC", wing.mac),
        ("aw", wing.lift_slope),
        ("hw", neutral - c.cg_position),
        ("ew", span_efficiency),
        ("Downwash", downwash),
        ("St", tail.area),
        ("at", tail.lift_slope),
        ("lt", c.tail_arm),
        ("deMAX", max_elevator),
        ("tau", elevator_effectiveness),
        ("drMAX", max_rudder),
        ("CGEMIN", ground_effect_min),
        ("Cyb", a.cy_beta),
        ("Cyp", a.cy_p),
        ("Cyr", a.cy_r),
        ("Cydr", a.cy_rudder),
        ("Clb", a.roll_beta),
        ("Clp", a.roll_p),
        ("Clr", a.roll_r),
        ("Cldr", a.roll_rudder),
        ("Cnb", a.yaw_beta),
        ("Cnp", a.yaw_p),
        ("Cnr", a.yaw_r),
        ("Cndr", a.yaw_rudder),
        ("Plane_cog", c.cg_position),
        ("pilot_mass", c.pilot_mass),
        ("pilot_neutral", pilot_neutral),
    ]
