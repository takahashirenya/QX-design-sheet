"""全機の空力計算を条件を変えて繰り返す（VBA「Plane_calculation」と解析マクロの移植）。

主翼・水平尾翼・垂直尾翼・カウルを同じ飛行状態で計算し、全機の係数にまとめる。
迎角や横滑り角を振った解析、つり合い飛行のポーラーカーブ、高度別の比較を行う。
角度は [deg]、力は [N]、モーメントは頭上げが正。
"""

import contextlib
import io
import math
from dataclasses import dataclass, replace

import numpy as np

from aircraft.linear_wing import solve_linear_wing
from aircraft.tail_surface import (
    SurfaceGeometry,
    solve_horizontal_tail,
    solve_vertical_tail,
)
from aircraft.whole_aircraft import AircraftConfig, cowl_drag_coefficient

OUT_OF_GROUND_EFFECT = 1.0e6  # 地面効果なしとみなす高度 [m]


@dataclass(frozen=True)
class AircraftModel:
    """解析のあいだ変わらない機体の情報。"""

    wing: dict  # LLT.vlm_wing と同じ形の主翼の諸元
    wing_data: dict  # 同じく、パネルごとの値
    tail: SurfaceGeometry
    fin: SurfaceGeometry
    config: AircraftConfig
    tail_incidence: float  # 水平尾翼の取り付け角 [deg]
    cowl_polynomial: np.ndarray  # カウルの抗力に使う Cdp 多項式
    cowl_cm: float  # カウルのピッチングモーメント係数。迎角によらず一定とする
    cm_elevator: float  # Cmδe [1/deg]


@dataclass(frozen=True)
class PlaneResult:
    area: float  # 主翼面積 [m^2]
    cl: float
    cd: float
    cdi: float
    cdp: float
    cm_cg: float
    lift_slope: float  # [1/deg]
    lift: float
    drag: float
    drag_induced: float
    drag_parasite: float
    roll_moment: float
    pitch_moment: float
    yaw_moment: float

    @property
    def lift_drag(self):
        return self.cl / self.cd


def wing_state(state):
    """FlightState を LLT の辞書にする。LLT の "mu" は動粘性係数。"""
    return {
        "Vair": state.airspeed,
        "rho": state.density,
        "mu": state.kinematic_viscosity,
        "alpha": state.alpha,
        "beta": state.beta,
        "p": state.p,
        "r": state.r,
        "dh": state.cg_shift,
        "hE": state.height,
    }


def _vlm_wing(wing, data, state):
    from LLT import vlm_wing  # xlwings を読み込むので、使うときだけ import する

    work = dict(wing)
    with contextlib.redirect_stdout(io.StringIO()):  # 反復ごとの収束表示を抑える
        return vlm_wing(work, wing_state(state), data, True), work


def wing_deflection(wing, data, state):
    """飛行中にたわんだ右翼の桁の位置。翼根から翼端の順の (y, z) [m]。"""
    result, _ = _vlm_wing(wing, data, state)
    n = result["n"]
    return np.column_stack([result["y"][n:], result["z"][n:]])


def solve_wing(wing, data, state, linear=False):
    """主翼を計算し、LLT の Specifications と epsilon（平均吹きおろし角）を返す。"""
    if linear:
        return solve_linear_wing(wing, wing_state(state), data)
    result, work = _vlm_wing(wing, data, state)
    specifications = dict(result["Specifications"])
    specifications["epsilon"] = work["epsilon"]
    return specifications


def evaluate_plane(model, state, linear=True):
    """全機の空力係数と力・モーメントを求める。

    VBAのまま残した点
    - 全機の揚力傾斜では、吹きおろしの項 ∂ε/∂α が常に0になる（変数の参照先の誤り）。
    - 誘導抗力 [N] の合計に、水平尾翼の分が2回入る（係数 CDi は1回）。
    """
    c = model.config
    wing = solve_wing(model.wing, model.wing_data, state, linear)
    downwash = 2.0 * wing["epsilon"] if c.tail_type == "Conventional" else 0.0
    area, mac = wing["S"], wing["chord_mac"]
    tail = solve_horizontal_tail(
        model.tail, state, model.tail_incidence, downwash, c.tail_arm, mac
    )
    fin, _ = solve_vertical_tail(
        model.fin, state, c.fin_arm, c.fin_bottom, area, wing["b"]
    )
    cowl_only = cowl_drag_coefficient(
        model.cowl_polynomial,
        c.cowl_cd,
        state.alpha,
        state.airspeed,
        c.cowl_length,
        state.density,
        state.kinematic_viscosity,
    )
    cowl_cd = c.interference * (cowl_only + c.body_area / c.cowl_area * c.body_cd)
    q = state.dynamic_pressure
    cowl_drag = q * c.cowl_area * cowl_cd
    cowl_moment = q * c.cowl_area * model.cowl_cm * c.cowl_length

    tail_ratio, fin_ratio = tail.area / area, fin.area / area
    cowl_ratio = c.cowl_area / area
    tail_volume = tail_ratio * c.tail_arm / mac
    wings_cdp = wing["Cdp"] + tail_ratio * tail.cdp + fin_ratio * fin.cdp
    wings_cd = wing["CD"] + tail_ratio * tail.cd + fin_ratio * fin.cd
    wings_drag = wing["Drag"] + tail.drag + fin.drag
    return PlaneResult(
        area=area,
        cl=wing["CL"] + tail_ratio * tail.cl,
        cd=wings_cd + cowl_ratio * cowl_cd,
        cdi=wing["CDi"] + tail_ratio * tail.cdi + fin_ratio * fin.cdi,
        cdp=wings_cdp + cowl_ratio * cowl_cd,
        cm_cg=wing["Cm_cg"]
        - wing["CD"] * c.cg_height / mac
        - c.tail_efficiency * tail_volume * tail.cl
        + cowl_ratio * c.cowl_length / mac * model.cowl_cm,
        lift_slope=wing["aw"] + c.tail_efficiency * tail_ratio * tail.lift_slope,
        lift=wing["Lift"] + tail.lift,
        drag=wings_drag + cowl_drag,
        drag_induced=wing["Drag_induced"] + 2.0 * tail.drag_induced + fin.drag_induced,
        drag_parasite=wing["Drag_parasite"]
        + tail.drag_parasite
        + fin.drag_parasite
        + cowl_drag,
        roll_moment=wing["L_roll"] + tail.roll_moment + fin.roll_moment,
        pitch_moment=wing["M_pitch"]
        - wing["Drag"] * c.cg_height
        + tail.pitch_moment
        + cowl_moment,
        yaw_moment=wing["N_yaw"] + fin.yaw_moment,
    )


# ---------------------------------------------------------------- 迎角・横滑り角を振る


@dataclass(frozen=True)
class PolarPoint:
    """解析シートの1行。angle は迎角、または横滑り角 [deg]。"""

    angle: float
    airspeed: float
    cl: float
    cdi: float
    cdp: float
    cd: float
    cm: float  # 主翼と全機は重心まわり、水平尾翼は桁位置まわり
    cm_ac: float = math.nan  # 主翼だけ

    @property
    def lift_drag(self):
        return self.cl / self.cd if self.cd else math.nan


def angle_range(first, last, step):
    """両端を含む等間隔の角度。"""
    return [first + step * i for i in range(round((last - first) / step) + 1)]


WING_ALPHAS = angle_range(-8.0, 15.0, 0.5)
WING_BETAS = angle_range(0.0, 30.0, 1.0)
TAIL_ALPHAS = angle_range(-10.0, 10.0, 0.5)
FIN_BETAS = angle_range(-10.0, 10.0, 0.5)
PLANE_ALPHAS = angle_range(-10.0, 20.0, 1.0)


def _wing_point(angle, state, wing):
    return PolarPoint(
        angle=angle,
        airspeed=state.airspeed,
        cl=wing["CL"],
        cdi=wing["CDi"],
        cdp=wing["Cdp"],
        cd=wing["CD"],
        cm=wing["Cm_cg"],
        cm_ac=wing["Cm_ac"],
    )


def _surface_point(angle, state, surface):
    return PolarPoint(
        angle=angle,
        airspeed=state.airspeed,
        cl=surface.cl,
        cdi=surface.cdi,
        cdp=surface.cdp,
        cd=surface.cd,
        cm=surface.cm_ac,
    )


def sweep_wing_alpha(wing, data, state, alphas=WING_ALPHAS, linear=False):
    """主翼だけの迎角解析（VBA「主翼解析」）。"""
    for alpha in alphas:
        now = replace(state, alpha=alpha)
        yield _wing_point(alpha, now, solve_wing(wing, data, now, linear))


def sweep_wing_beta(wing, data, state, betas=WING_BETAS, linear=False):
    """主翼だけの横滑り角解析（VBA「主翼解析beta」）。"""
    for beta in betas:
        now = replace(state, beta=beta)
        yield _wing_point(beta, now, solve_wing(wing, data, now, linear))


def sweep_tail_alpha(geometry, state, alphas=TAIL_ALPHAS):
    """水平尾翼だけの迎角解析。取り付け角と吹きおろし角は0とする。"""
    for alpha in alphas:
        now = replace(state, alpha=alpha)
        result = solve_horizontal_tail(geometry, now, 0.0, 0.0, 0.0, 0.0)
        yield _surface_point(alpha, now, result)


def sweep_fin_beta(geometry, state, fin_arm, betas=FIN_BETAS):
    """垂直尾翼だけの横滑り角解析。"""
    for beta in betas:
        now = replace(state, beta=beta)
        # 係数は重心位置や主翼の大きさによらないので、代わりの値を渡す
        result, _ = solve_vertical_tail(geometry, now, fin_arm, 0.0, 1.0, 1.0)
        yield _surface_point(beta, now, result)


def sweep_plane_alpha(model, state, alphas=PLANE_ALPHAS, linear=False):
    """全機の迎角解析（VBA「全機解析」）。"""
    for alpha in alphas:
        now = replace(state, alpha=alpha)
        r = evaluate_plane(model, now, linear)
        yield PolarPoint(alpha, now.airspeed, r.cl, r.cdi, r.cdp, r.cd, r.cm_cg)


# ---------------------------------------------------------------- つり合い飛行


@dataclass(frozen=True)
class TrimPoint:
    """1つの迎角でつり合った飛行。速度は、重量と揚力がつり合う値 [m/s]。"""

    alpha: float
    airspeed: float
    cl: float
    cd: float
    cm: float
    path_angle: float  # 経路角 [deg]（下向きが負）
    horizontal_speed: float
    vertical_speed: float  # 上向きが正
    elevator: float  # [deg]
    cg_shift: float  # [-]

    @property
    def lift_drag(self):
        return self.cl / self.cd


TRIM_ALPHAS = angle_range(-2.0, 10.0, 0.5)
TRIM_START_SPEED = 15.0  # [m/s]
TRIM_TOLERANCE = 0.0005  # ピッチングモーメント係数の収束判定


def trim_polar(
    model, state, by_cg_shift, alphas=TRIM_ALPHAS, max_iterations=200, linear=True
):
    """つり合い飛行のポーラーカーブ（VBA「Polar_analysis」）。

    迎角ごとに、揚力と重量がつり合う速度と、重心まわりのモーメントが0になる
    重心移動（by_cg_shift=True）または舵角を求める。揚力係数が負の迎角は結果に含めない。
    つり合いの初期値は1つ前の迎角の結果を使う。

    VBAの反復上限は32767回だが、つり合わない条件で止まらないよう max_iterations で
    打ち切り、例外にする。
    """
    weight = (model.config.airframe_mass + model.config.pilot_mass) * (
        model.config.gravity
    )
    points = []
    state = replace(state, airspeed=TRIM_START_SPEED)
    for alpha in alphas:
        state = replace(state, alpha=alpha)
        plane = evaluate_plane(model, state, linear)
        for _ in range(max_iterations):
            if plane.cl < 0.0:
                break
            speed = math.sqrt(2.0 * weight / (state.density * plane.area * plane.cl))
            state = replace(state, airspeed=speed)
            plane = evaluate_plane(model, state, linear)
            if abs(plane.cm_cg) < TRIM_TOLERANCE:
                break
            if by_cg_shift:
                shift = state.cg_shift + plane.cm_cg / plane.cl
                state = replace(state, cg_shift=shift)
            else:
                elevator = state.elevator - plane.cm_cg / model.cm_elevator
                state = replace(state, elevator=elevator)
        else:
            raise RuntimeError(f"迎角 {alpha} 度でつり合いが求まりませんでした")
        if plane.cl < 0.0:
            state = replace(state, airspeed=TRIM_START_SPEED)
            continue
        path = -math.atan(plane.cd / plane.cl)
        points.append(
            TrimPoint(
                alpha=alpha,
                airspeed=state.airspeed,
                cl=plane.cl,
                cd=plane.cd,
                cm=0.0,  # 収束したら0とみなす（VBAと同じ）
                path_angle=math.degrees(path),
                horizontal_speed=state.airspeed * math.cos(path),
                vertical_speed=state.airspeed * math.sin(path),
                elevator=state.elevator,
                cg_shift=state.cg_shift,
            )
        )
    return points


def path_angle_in_wind(point, headwind=0.0, updraft=0.0):
    """対地の経路角 [deg]。headwind は向かい風、updraft は対気の上下速度の補正 [m/s]。

    シートの γopt の式 atan((w − 上下の突風)/(u − 向かい風)) と同じ。
    """
    return math.degrees(
        math.atan(
            (point.vertical_speed - updraft) / (point.horizontal_speed - headwind)
        )
    )


def best_glide(points, headwind=0.0, updraft=0.0):
    """風の中で最も遠くまで滑空できる点を返す。"""
    return max(points, key=lambda p: path_angle_in_wind(p, headwind, updraft))


POLAR_HEIGHTS = tuple(float(h) for h in range(1, 11))  # [m]


def trim_polar_by_height(
    model, state, by_cg_shift, heights=POLAR_HEIGHTS, alphas=TRIM_ALPHAS, linear=True
):
    """高度 [m] ごとのポーラーカーブ（VBA「高度別ポーラー解析」）。"""
    return {
        h: trim_polar(
            model, replace(state, height=h), by_cg_shift, alphas, linear=linear
        )
        for h in heights
    }


# ---------------------------------------------------------------- 地面効果

GROUND_HEIGHTS = tuple(15.0 - 0.5 * i for i in range(30))  # [m]


def ground_effect(model, state, heights=GROUND_HEIGHTS, linear=False):
    """高度を振った結果と、地面効果がないときの結果を返す（VBA「地面効果比較」）。"""
    results = {
        h: evaluate_plane(model, replace(state, height=h), linear) for h in heights
    }
    free = evaluate_plane(model, replace(state, height=OUT_OF_GROUND_EFFECT), linear)
    return results, free


def fit_height_ratio(heights, ratios, degree=3):
    """地面効果による変化率を高度の多項式で近似し、低次から係数を返す。

    VBA「地面効果係数計算」と同じ最小二乗法。
    """
    return np.polynomial.polynomial.polyfit(heights, ratios, degree)
