"""水平尾翼・垂直尾翼の渦格子法（VBA「渦格子法_tail」「渦格子法_fin」の移植）。

参考文献: 牧野光雄『航空力学の基礎（第3版）』p.148-156

座標系
- 水平尾翼: x 後方、y 右翼側、z 上方が正。原点は翼中心の桁位置。
- 垂直尾翼: x 後方、y 上端側、z 左翼側が正。原点は翼下端の桁位置。

角度は [deg]、長さは [m]、力は [N]。
Excelの結果を再現するため、VBAの癖もそのまま残している（docs/porting.md を参照）。
"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from LLT_function.calculate_aero import polynomial_terms

_RAD = math.pi / 180.0
_DEG = 180.0 / math.pi


@dataclass(frozen=True)
class AirfoilPolynomial:
    """断面係数の多項式。α は [deg]。項の並びは LLT_function.calculate_aero と同じ。

    移植元のブックの15項と、リポジトリのブックの翼型シートの16項のどちらでもよい。
    """

    cl: np.ndarray
    cdp: np.ndarray
    cm: np.ndarray

    def evaluate(self, alpha, reynolds):
        """(Cl, Cdp, Cm) を返す。Cm は空力中心まわり。"""
        terms, _ = polynomial_terms(alpha, reynolds, np.log10(reynolds), len(self.cl))
        return self.cl @ terms, self.cdp @ terms, self.cm @ terms


@dataclass(frozen=True, eq=False)
class SurfaceGeometry:
    """尾翼の形。作ったあとで配列の中身を書き換えないこと（計算結果を使い回すため）。"""

    chord_nodes: np.ndarray  # リブ位置のコード長 [m]（水平尾翼: 中心→翼端、垂直: 下→上）
    dy: float  # リブ間隔 [m]
    chord_div: int  # コード方向分割数
    spar_position: float  # 桁位置 [-]
    ac_position: float  # 空力中心位置 [-]
    camber: np.ndarray  # キャンバーライン zc/c の多項式係数（x/c の0〜8次）
    airfoil: AirfoilPolynomial


@dataclass(frozen=True)
class SurfaceResult:
    """尾翼の計算結果。配列はパネルごとで、geometry の並びの順。"""

    area: float  # 翼面積 S [m^2]
    span: float  # 翼幅 b [m]
    aspect_ratio: float
    mac: float  # 平均空力翼弦長 [m]
    area_centroid: float  # 片翼面積重心 y_ [m]
    efficiency: float  # 翼効率 e [-]
    cla: float  # 二次元揚力傾斜 [1/deg]
    lift_slope: float  # 三次元揚力傾斜 [1/deg]
    cl: float
    cdp: float  # 有害抗力係数
    cdi: float  # 誘導抗力係数
    cd: float
    cm_ac: float
    lift: float  # [N]。垂直尾翼では横力
    drag_parasite: float  # [N]
    drag_induced: float  # [N]
    drag: float  # [N]
    roll_moment: float  # [N・m]
    pitch_moment: float  # [N・m] 頭上げが正
    yaw_moment: float  # [N・m]
    alpha_effective: np.ndarray  # 有効迎角 [deg]
    reynolds: np.ndarray
    section_cl: np.ndarray
    section_cdp: np.ndarray
    section_cm_ac: np.ndarray
    section_cm_spar: np.ndarray  # 桁位置まわり
    circulation: np.ndarray  # コード方向に足した循環 [m^2/s]
    downwash: np.ndarray  # 吹きおろし速度 [m/s]
    alpha_induced: np.ndarray  # 誘導迎角 [deg]


@dataclass(frozen=True)
class FinDerivatives:
    """垂直尾翼の安定微係数。β微分は [1/deg]、角速度の微分は [1/rad]。"""

    cy_beta: float
    cy_p: float
    cy_r: float
    cl_beta: float
    cl_p: float
    cl_r: float
    cn_beta: float
    cn_p: float
    cn_r: float


def _nodes(geometry, symmetric):
    """リブ位置のコード長と y [m]。水平尾翼は片側の値を左右に並べる。"""
    chord = np.asarray(geometry.chord_nodes, dtype=float)
    n = len(chord) - 1
    if symmetric:
        chord = np.concatenate([chord[:0:-1], chord])
        return chord, geometry.dy * np.arange(-n, n + 1)
    return chord, geometry.dy * np.arange(n + 1)


@lru_cache(maxsize=16)
def _unit_circulation(geometry, symmetric):
    """速度1 m/s のときの循環を、sin(α) に比例する分と cos(α) に比例する分に分けて返す。

    影響係数は形だけで決まり、右辺は sin(α − 勾配) なので、同じ翼なら迎角や速度を
    変えても連立方程式を解き直さなくてよい。symmetric は左右対称の翼（水平尾翼）か。
    戻り値は (sin の分, cos の分)。どちらもコード方向に足した値。
    """
    chord, y = _nodes(geometry, symmetric)
    m = geometry.chord_div
    strips = len(chord) - 1
    fraction = np.arange(m + 1) / m
    x = chord[:, None] * (fraction - geometry.spar_position)
    z = chord[:, None] * np.polynomial.polynomial.polyval(fraction, geometry.camber)

    # 渦は各パネルの前縁から1/4、コントロールポイントは3/4の位置
    x_vortex = (3.0 * x[:, :-1] + x[:, 1:]) / 4.0
    x_control = (x[:, :-1] + 3.0 * x[:, 1:]) / 4.0
    cx = ((x_control[:-1] + x_control[1:]) / 2.0).ravel()
    x1 = x_vortex[:-1].ravel()
    x2 = x_vortex[1:].ravel()
    y1, y2 = y[:-1], y[1:]
    y_mid = (y1 + y2) / 2.0
    cy = np.repeat(y_mid, m)
    slope = (np.diff((z[:-1] + z[1:]) / 2.0) / np.diff((x[:-1] + x[1:]) / 2.0)).ravel()

    dx1 = cx[:, None] - x1
    dx2 = cx[:, None] - x2
    dy1 = cy[:, None] - np.repeat(y1, m)
    dy2 = cy[:, None] - np.repeat(y2, m)
    r1 = np.hypot(dx1, dy1)
    r2 = np.hypot(dx2, dy2)
    sx, sy = dx1 - dx2, dy1 - dy2
    influence = (
        ((sx * dx1 + sy * dy1) / r1 - (sx * dx2 + sy * dy2) / r2)
        / (dx1 * dy2 - dy1 * dx2)
        - (1.0 + dx1 / r1) / dy1
        + (1.0 + dx2 / r2) / dy2
    )
    rhs = -4.0 * math.pi * np.stack([np.cos(slope), -np.sin(slope)], axis=1)
    solved = np.linalg.solve(influence, rhs).reshape(strips, m, 2).sum(axis=1)
    return solved[:, 0], solved[:, 1]


def _circulation(geometry, symmetric, state, alpha):
    """コード方向に足した循環 [m^2/s]。"""
    with_sin, with_cos = _unit_circulation(geometry, symmetric)
    angle = alpha * _RAD
    return state.airspeed * (with_sin * math.sin(angle) + with_cos * math.cos(angle))


def _downwash(circulation, y1, y2, y_mid):
    kernel = 1.0 / (y1 - y_mid[:, None]) - 1.0 / (y2 - y_mid[:, None])
    return kernel @ circulation / (4.0 * math.pi)


def _section(geometry, state, chord_cp, alpha_effective):
    """断面係数と、パネルごとの有害抗力 [N]・桁まわりモーメント [N・m]。"""
    reynolds = state.airspeed * chord_cp / state.kinematic_viscosity
    cl, cdp, cm_ac = geometry.airfoil.evaluate(alpha_effective, reynolds)
    cm_spar = cm_ac + cl * (geometry.spar_position - geometry.ac_position)
    q_area = state.dynamic_pressure * chord_cp * geometry.dy
    return reynolds, cl, cdp, cm_ac, cm_spar, q_area * cdp, q_area * chord_cp * cm_spar


def _lift_slope(cla, aspect_ratio):
    """二次元揚力傾斜から三次元揚力傾斜 [1/deg] を求める。"""
    a0 = cla * _DEG
    return a0 / (1.0 + a0 / (math.pi * aspect_ratio)) * _RAD


def _efficiency(cl, cdi, aspect_ratio):
    if cdi == 0.0:
        return math.nan
    return abs(cl * cl / (cdi * math.pi * aspect_ratio))


def solve_horizontal_tail(
    geometry, state, incidence, downwash_angle, tail_arm, wing_mac
):
    """水平尾翼を計算する。

    incidence: 取り付け角 [deg]、downwash_angle: 尾翼位置の吹きおろし角 [deg]、
    tail_arm: 重心から水平尾翼空力中心までの距離 lt [m]、
    wing_mac: 主翼の平均空力翼弦長 [m]。

    ピッチ角速度 state.q は使わない。VBAは q による迎角変化を変数名の綴り違い
    （alphat_tail）へ代入しており、結果に入っていないため、それに合わせている。
    """
    n = len(geometry.chord_nodes) - 1
    dy = geometry.dy
    chord, y = _nodes(geometry, symmetric=True)
    chord_cp = (chord[:-1] + chord[1:]) / 2.0
    y1, y2 = y[:-1], y[1:]
    y_mid = (y1 + y2) / 2.0
    alpha = state.alpha + incidence + state.elevator - downwash_angle

    circulation = _circulation(geometry, True, state, alpha)
    wi = _downwash(circulation, y1, y2, y_mid)
    alpha_induced = _DEG * np.arctan(wi / state.airspeed)
    alpha_effective = alpha + alpha_induced
    reynolds, cl, cdp, cm_ac, cm_spar, d_drag, d_moment = _section(
        geometry, state, chord_cp, alpha_effective
    )

    rho_gamma = state.density * circulation * dy
    lift = float(np.sum(rho_gamma * state.airspeed))
    drag_induced = float(np.sum(np.abs(rho_gamma * wi)))
    drag_parasite = float(np.sum(d_drag))
    moment = float(np.sum(d_moment))

    area = 2.0 * float(np.sum(chord_cp[n:])) * dy
    span = 2.0 * float(y[-1])
    aspect_ratio = span**2 / area
    mac = 2.0 / area * float(np.sum(chord_cp[n:] ** 2)) * dy
    q_area = state.dynamic_pressure * area
    cla = float(geometry.airfoil.cl[1])
    total_cl = lift / q_area
    total_cdp = drag_parasite / q_area
    total_cdi = drag_induced / q_area

    return SurfaceResult(
        area=area,
        span=span,
        aspect_ratio=aspect_ratio,
        mac=mac,
        # VBAは右翼の y に負号を付けて足すため、負の値になる
        area_centroid=-2.0 / area * float(np.sum(chord_cp[n:] * y_mid[n:])) * dy,
        efficiency=_efficiency(total_cl, total_cdi, aspect_ratio),
        cla=cla,
        lift_slope=_lift_slope(cla, aspect_ratio),
        cl=total_cl,
        cdp=total_cdp,
        cdi=total_cdi,
        cd=total_cdp + total_cdi,
        # VBAの Cm_ac は、桁まわりのモーメントを足したもの
        cm_ac=moment / (q_area * mac),
        lift=lift,
        drag_parasite=drag_parasite,
        drag_induced=drag_induced,
        drag=drag_parasite + drag_induced,
        roll_moment=0.0,
        pitch_moment=moment - lift * (tail_arm + wing_mac * state.cg_shift),
        yaw_moment=0.0,
        alpha_effective=alpha_effective,
        reynolds=reynolds,
        section_cl=cl,
        section_cdp=cdp,
        section_cm_ac=cm_ac,
        section_cm_spar=cm_spar,
        circulation=circulation,
        downwash=wi,
        alpha_induced=alpha_induced,
    )


def solve_vertical_tail(geometry, state, fin_arm, fin_bottom, wing_area, wing_span):
    """垂直尾翼を計算し、(SurfaceResult, FinDerivatives) を返す。

    fin_arm: 重心から垂直尾翼空力中心までの距離 lf [m]、
    fin_bottom: 重心から測った垂直尾翼下端の高さ zf [m]。
    """
    dy = geometry.dy
    chord, y = _nodes(geometry, symmetric=False)
    chord_cp = (chord[:-1] + chord[1:]) / 2.0
    y1, y2 = y[:-1], y[1:]
    y_mid = (y1 + y2) / 2.0
    # VBAのまま。r は [deg/s] なので第3項は [deg] になる
    alpha = state.beta - state.rudder - fin_arm * state.r / state.airspeed

    circulation = _circulation(geometry, False, state, alpha)
    # VBAは吹きおろしの計算だけ、循環を上下逆に並べて使っている
    wi = _downwash(circulation[::-1], y1, y2, y_mid)
    alpha_induced = _DEG * np.arctan(wi / state.airspeed)
    alpha_effective = alpha + alpha_induced
    reynolds, cl, cdp, cm_ac, cm_spar, d_drag, _ = _section(
        geometry, state, chord_cp, alpha_effective
    )

    rho_gamma = state.density * circulation * dy
    lift = float(np.sum(rho_gamma * state.airspeed))
    drag_induced = -float(np.sum(rho_gamma * wi))
    drag_parasite = float(np.sum(d_drag))

    area = float(np.sum(chord_cp)) * dy
    span = float(y[-1])
    aspect_ratio = span**2 / area
    mac = float(np.sum(chord_cp**2)) * dy / area
    centroid = float(np.sum(chord_cp * y_mid)) * dy / area
    q_area = state.dynamic_pressure * area
    cla = float(geometry.airfoil.cl[1])
    slope = _lift_slope(cla, aspect_ratio)
    total_cl = lift / q_area
    total_cdp = drag_parasite / q_area
    total_cdi = drag_induced / q_area
    height = fin_bottom + centroid

    result = SurfaceResult(
        area=area,
        span=span,
        aspect_ratio=aspect_ratio,
        mac=mac,
        area_centroid=centroid,
        efficiency=_efficiency(total_cl, total_cdi, aspect_ratio),
        cla=cla,
        lift_slope=slope,
        cl=total_cl,
        cdp=total_cdp,
        cdi=total_cdi,
        cd=total_cdp + total_cdi,
        cm_ac=0.0,  # VBAは0にしたままの M_pitch から計算している
        lift=lift,
        drag_parasite=drag_parasite,
        drag_induced=drag_induced,
        drag=drag_parasite + drag_induced,
        roll_moment=-lift * height,
        pitch_moment=0.0,
        yaw_moment=lift * fin_arm,
        alpha_effective=alpha_effective,
        reynolds=reynolds,
        section_cl=cl,
        section_cdp=cdp,
        section_cm_ac=cm_ac,
        section_cm_spar=cm_spar,
        circulation=circulation,
        downwash=wi,
        alpha_induced=alpha_induced,
    )

    ratio = area / wing_area * slope
    cy_beta = -ratio
    cy_p = -ratio * _DEG * 2.0 * height / wing_span
    cy_r = ratio * _DEG * 2.0 * fin_arm / wing_span
    derivatives = FinDerivatives(
        cy_beta=cy_beta,
        cy_p=cy_p,
        cy_r=cy_r,
        cl_beta=cy_beta * height / wing_span,
        cl_p=cy_p * height / wing_span,
        cl_r=cy_r * height / wing_span,
        cn_beta=-cy_beta * fin_arm / wing_span,
        cn_p=-cy_p * fin_arm / wing_span,
        cn_r=-cy_r * fin_arm / wing_span,
    )
    return result, derivatives
