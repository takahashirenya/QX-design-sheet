"""全機の空力係数・安定微係数・運動モード（シート「全機計算」の数式の移植）。

座標系（機体軸）: x 前方、y 右翼側、z 下方が正。モーメントは頭上げが正。
迎角の微分は [1/deg]、角速度の微分は [1/rad]。
式の出典はExcelの備考にある書籍（「青本」「白本」）で、番号は元のシートの記載による。
"""

import math
from dataclasses import dataclass

import numpy as np

from LLT_function.calculate_aero import polynomial_terms

_RAD = math.pi / 180.0
_DEG = 180.0 / math.pi


@dataclass(frozen=True)
class LateralDerivatives:
    """主翼または垂直尾翼の横・方向の微係数。"""

    cy_beta: float
    cy_p: float
    cy_r: float
    cl_beta: float
    cl_p: float
    cl_r: float
    cn_beta: float
    cn_p: float
    cn_r: float


@dataclass(frozen=True)
class SurfaceSummary:
    """全機計算に使う、翼ごとの代表値。長さ [m]、力 [N]、モーメント [N・m]。"""

    area: float
    span: float
    aspect_ratio: float
    mac: float
    area_centroid: float
    efficiency: float
    lift_slope: float  # 三次元揚力傾斜 [1/deg]
    cl: float
    cdp: float
    cd: float
    cm_ac: float
    drag: float
    roll_moment: float
    pitch_moment: float
    yaw_moment: float


@dataclass(frozen=True)
class AircraftConfig:
    airframe_mass: float  # 機体重量 [kg]
    pilot_mass: float  # パイロット重量 [kg]
    gravity: float  # [m/s^2]
    cg_position: float  # 重心位置 hcg [-]（主翼の平均空力翼弦長比）
    cg_height: float  # 重心の高さ Zcg [m]
    wing_ac: float  # 主翼の空力中心 [-]
    ixx: float  # [kg・m^2]
    iyy: float
    izz: float
    ixz: float
    tail_arm: float  # 重心−水平尾翼空力中心の距離 lt [m]
    fin_arm: float  # 重心−垂直尾翼空力中心の距離 lf [m]
    fin_bottom_height: float  # 垂直尾翼下端の高さ [m]（重心ではなく機体基準）
    tail_type: str  # "Conventional" または "T-Tail"
    tail_efficiency: float  # 水平尾翼効率 η
    elevator_effectiveness: float  # τe
    rudder_effectiveness: float  # シート上の記号は τt
    cowl_cd: float
    cowl_area: float  # [m^2]
    cowl_length: float  # [m]
    cowl_incidence: float  # [deg]
    cowl_volume: float  # [m^3]
    body_cd: float
    body_area: float  # [m^2]
    interference: float  # 干渉抗力の係数
    max_cl: float  # 全機の最大揚力係数
    platform_height: float  # [m]

    @property
    def fin_bottom(self):
        """重心から測った垂直尾翼下端の高さ zf [m]"""
        return self.fin_bottom_height - self.cg_height


@dataclass(frozen=True)
class AircraftResult:
    # 重量と代表速度
    mass: float  # [kg]
    weight: float  # [N]
    stall_speed: float  # [m/s]
    platform_speed: float  # プラットホームからの落下で得る速度 [m/s]
    min_drag_speed: float  # [m/s]
    # 容積比と空力係数
    tail_volume: float
    fin_volume: float
    downwash_slope: float  # ∂ε/∂α
    cl: float
    cd: float
    cdp: float
    cm: float  # 重心まわり
    lift_drag_wing: float  # カウルと胴体を除く揚抗比
    lift_drag: float  # 全機の揚抗比
    neutral_point: float  # hn（P70の式）
    # 力とモーメント
    lift: float  # [N]
    drag: float  # [N]
    excess_lift: float  # 余剰揚力 [kgf]
    roll_moment: float  # [N・m]
    pitch_moment: float
    yaw_moment: float
    # 無次元微係数（縦）
    cl_alpha: float
    cl_elevator: float
    cd_alpha: float
    cm_alpha: float
    cm_elevator: float
    cm_q: float
    cm_alpha_dot: float
    # 無次元微係数（横・方向）
    cy_beta: float
    cy_rudder: float
    roll_beta: float
    roll_rudder: float
    yaw_beta: float
    yaw_rudder: float
    roll_p: float
    roll_r: float
    yaw_p: float
    yaw_r: float
    cy_p: float
    cy_r: float
    # つり合い飛行
    trim_mass: float  # [kg]
    path_angle: float  # 経路角 γ0 [deg]
    pitch_angle: float  # 姿勢角 θ0 [deg]
    # 有次元微係数（縦）
    x_u: float
    x_alpha: float
    z_u: float
    z_alpha: float
    z_elevator: float
    m_alpha: float
    m_elevator: float
    m_q: float
    m_alpha_dot: float
    # 有次元微係数（横・方向）
    y_beta: float
    y_rudder: float
    l_beta: float
    l_rudder: float
    l_p: float
    l_r: float
    n_beta: float
    n_rudder: float
    n_p: float
    n_r: float
    y_p: float
    y_r: float
    # 運動モード。振動しないモードでは減衰固有角振動数と周期が nan になる
    short_period_omega: float  # [rad/s]
    short_period_damping: float
    short_period_omega_d: float
    short_period_period: float  # [s]
    phugoid_omega: float
    phugoid_damping: float
    phugoid_omega_d: float
    phugoid_period: float
    dutch_roll_omega: float
    dutch_roll_damping: float
    dutch_roll_omega_d: float
    dutch_roll_period: float
    spiral_inverse_time: float  # 1/Ts [1/s]。正なら安定
    spiral_double_time: float  # 応答が2倍になる時間 [s]
    roll_inverse_time: float  # 1/TR [1/s]


@dataclass(frozen=True)
class CgShiftDerivatives:
    """重心移動量 δh（平均空力翼弦長で割った値）に関する微係数。"""

    cm: float  # Cmδh [-]
    cm_alpha: float  # Cmα の変化 [1/deg]
    cm_q: float  # Cmq の変化 [1/rad]
    cm_alpha_dot: float  # Cmα̇ の変化 [1/rad]
    m_alpha: float  # Mα の変化 [1/s^2]
    m_q: float  # Mq の変化 [1/s]
    m_alpha_dot: float  # Mα̇ の変化 [1/s]
    m: float  # Mδh [deg/s^2]


def cg_shift_derivatives(aircraft, wing, tail, config, state):
    """重心を後ろへ動かしたときの、縦の微係数の変化を求める。

    aircraft は evaluate の結果。wing, tail は evaluate の引数と同じ。
    """
    tail_ratio = tail.area / wing.area
    downwash = aircraft.downwash_slope
    neutral_shift = (
        config.tail_efficiency
        * tail_ratio
        * (tail.lift_slope / wing.lift_slope)
        * downwash
    )
    cm = -aircraft.cl
    cm_alpha = aircraft.cl_alpha * (neutral_shift - 1.0)
    cm_q = 2.0 * tail_ratio * tail.lift_slope * _DEG
    rate = (
        state.density
        * state.airspeed
        * wing.area
        * wing.mac**2
        / (4.0 * config.iyy)
    )
    static = 2.0 * rate * state.airspeed / wing.mac * _DEG
    return CgShiftDerivatives(
        cm=cm,
        cm_alpha=cm_alpha,
        cm_q=cm_q,
        cm_alpha_dot=cm_q * downwash,
        m_alpha=static * cm_alpha,
        m_q=rate * cm_q,
        m_alpha_dot=rate * cm_q * downwash,
        m=static * cm,
    )


def cowl_drag_coefficient(
    cdp_coefficients, cd_zero, alpha, airspeed, length, density, kinematic_viscosity
):
    """カウルの抗力係数（VBA Cowl_Calculation の結果表示分）。

    垂直尾翼翼型の抗力曲線を、迎角0度で cd_zero になるように拡大縮小する。

    VBAはレイノルズ数を求めるとき、動粘性係数ではなく空気密度で割っている。15項の係数
    （移植元のブック）では、結果を合わせるためそのまま残す。16項の係数（リポジトリの
    ブック）は log Re の式で、その値を入れると意味のない結果になるので、動粘性係数で割る。
    """
    count = len(cdp_coefficients)
    reynolds = airspeed * length / (density if count == 15 else kinematic_viscosity)
    terms, _ = polynomial_terms(
        np.array([alpha, 0.0]), reynolds, math.log10(reynolds), count
    )
    now, zero = np.asarray(cdp_coefficients) @ terms
    return cd_zero / zero * now


def _sqrt(value):
    return math.sqrt(value) if value >= 0.0 else math.nan


def _oscillation(omega, damping):
    omega_d = omega * _sqrt(1.0 - damping * damping)
    return omega_d, 2.0 * math.pi / omega_d if omega_d else math.nan


def evaluate(wing, wing_lateral, tail, fin, fin_lateral, config, state):
    """翼ごとの結果から全機の値を求める。

    wing, tail, fin: SurfaceSummary と同じ属性を持つもの（SurfaceResult も使える）
    wing_lateral, fin_lateral: LateralDerivatives と同じ属性を持つもの
    """
    c = config
    rho, v = state.density, state.airspeed
    s, b, mac = wing.area, wing.span, wing.mac
    q = state.dynamic_pressure
    g = c.gravity
    zf = c.fin_bottom
    tail_ratio, fin_ratio = tail.area / s, fin.area / s
    eta = c.tail_efficiency

    mass = c.airframe_mass + c.pilot_mass
    weight = mass * g

    # 容積比と空力係数
    tail_volume = tail.area * c.tail_arm / (s * mac)
    fin_volume = c.fin_arm * fin.area / (b * s)
    downwash_slope = 0.0
    if c.tail_type == "Conventional":
        downwash_slope = 2.0 * wing.lift_slope * _DEG / (math.pi * wing.aspect_ratio)
    body_drag = (
        c.cowl_cd * (c.cowl_area / s) + c.body_cd * (c.body_area / s)
    ) * c.interference
    cl = wing.cl + tail_ratio * tail.cl
    cd_wings = wing.cd + tail.cd * tail_ratio + fin.cd * fin_ratio
    cd = cd_wings + body_drag
    cdp = wing.cdp + tail.cdp * tail_ratio + fin.cdp * fin_ratio + body_drag

    cowl_cm = (
        2.0
        * math.radians(state.alpha + c.cowl_incidence)
        * c.cowl_volume
        / (c.cowl_area * c.cowl_length)
    )
    cm = (
        wing.cm_ac
        + wing.cl * (c.cg_position - state.cg_shift - c.wing_ac)
        - eta * tail_volume * tail.cl
        - (c.cg_height / mac) * wing.cd
        + c.cowl_area * c.cowl_length / (s * mac) * cowl_cm
    )
    lift = cl * q * s
    drag = cd * q * s

    # 無次元微係数（縦）
    slope_ratio = tail.lift_slope * (1.0 - downwash_slope)
    cl_alpha = wing.lift_slope + eta * tail_ratio * slope_ratio
    cl_elevator = tail.lift_slope * c.elevator_effectiveness
    cd_alpha = 2.0 * cl / (math.pi * wing.efficiency * wing.aspect_ratio) * cl_alpha
    # シートには空力中心位置の式が2つある。Cmα は I30 の式（主翼の揚力傾斜で割る）を使う
    neutral_for_cm = c.wing_ac + (tail.lift_slope / wing.lift_slope) * (
        1.0 - downwash_slope
    ) * tail_volume * eta
    neutral_point = c.wing_ac + slope_ratio * tail_volume / cl_alpha
    cm_alpha = wing.lift_slope * (c.cg_position - neutral_for_cm)
    cm_elevator = -tail_volume * tail.lift_slope * c.elevator_effectiveness
    cm_q = -2.0 * tail_volume * (c.tail_arm / mac) * tail.lift_slope * _DEG
    cm_alpha_dot = cm_q * downwash_slope

    # 無次元微係数（横・方向）
    fin_height = (zf + fin.area_centroid) / b
    fin_arm = c.fin_arm / b
    wl, fl = wing_lateral, fin_lateral
    rudder_slope = fin.lift_slope * c.rudder_effectiveness
    cy_beta = fl.cy_beta + wl.cy_beta
    cy_rudder = fin_ratio * rudder_slope
    roll_beta = wl.cl_beta + fl.cy_beta * fin_height
    roll_rudder = fin_height * fin_ratio * rudder_slope
    yaw_beta = wl.cn_beta - fl.cy_beta * fin_arm
    yaw_rudder = -fin_volume * rudder_slope
    roll_p = wl.cl_p + fl.cy_p * fin_height
    roll_r = wl.cl_r + fl.cy_r * fin_height
    yaw_p = wl.cn_p - fl.cy_p * fin_arm
    yaw_r = wl.cn_r - fl.cy_r * fin_arm
    cy_p = wl.cy_p + fl.cy_p
    cy_r = wl.cy_r + fl.cy_r

    # つり合い飛行
    m = math.sqrt(lift * lift + drag * drag) / g
    path_angle = -math.degrees(math.atan(cd / cl))
    pitch_angle = path_angle + state.alpha

    # 有次元微係数（縦）
    x_u = -rho * v * s / m * cd
    x_alpha = -rho * v * v * s / (2.0 * m) * (cd_alpha - cl * _RAD)
    z_u = -rho * s / m * cl * _DEG
    force = rho * v * s / (2.0 * m) * _DEG
    z_alpha = -force * (cl_alpha + 2.0 * cl * _RAD * math.tan(math.radians(state.alpha)))
    z_elevator = -force * cl_elevator
    stiffness = rho * v * v * s * mac / (2.0 * c.iyy) * _DEG
    damping = rho * v * s * mac * mac / (4.0 * c.iyy)
    m_alpha_dot = damping * cm_alpha_dot
    m_q = damping * cm_q
    # シートの Mu' などの「'」付きの値。Mu は0
    m_u1 = m_alpha_dot * z_u
    m_alpha1 = stiffness * cm_alpha + m_alpha_dot * z_alpha
    m_q1 = m_q + m_alpha_dot

    # 有次元微係数（横・方向）。慣性乗積の影響を含む
    product = 1.0 - c.ixz * c.ixz / (c.ixx * c.izz)
    ix, iz = c.ixx * product, c.izz * product
    kx, kz = c.ixz / c.ixx, c.ixz / c.izz
    l_static = rho * v * v * s * b / (2.0 * ix) * _DEG
    l_rate = rho * v * s * b * b / (4.0 * ix)
    n_static = rho * v * v * s * b / (2.0 * iz) * _DEG
    n_rate = rho * v * s * b * b / (4.0 * iz)
    y_beta = force * cy_beta
    y_rudder = force * cy_rudder
    l_beta = l_static * (roll_beta + kz * yaw_beta)
    l_rudder = l_static * (roll_rudder + kz * yaw_rudder)
    l_p = l_rate * (roll_p + kz * yaw_p)
    l_r = l_rate * (roll_r + kz * yaw_r)
    n_beta = n_static * (yaw_beta + kx * roll_beta)
    n_rudder = n_static * (yaw_rudder + kx * roll_rudder)
    n_p = n_rate * (yaw_p + kx * roll_p)
    n_r = n_rate * (yaw_r + kx * roll_r)

    # 運動モード
    alpha0 = state.alpha * _RAD
    sp_square = m_q1 * z_alpha - m_alpha1
    sp_omega = _sqrt(sp_square)
    sp_damping = (-m_q1 - z_alpha) / (2.0 * sp_omega)
    sp_omega_d, sp_period = _oscillation(sp_omega, sp_damping)

    ph_omega = _sqrt(g * _RAD * (m_alpha1 * z_u - m_u1 * z_alpha) / sp_square)
    ph_damping = (-x_u - m_u1 * (x_alpha - g * _RAD) / sp_square) / (2.0 * ph_omega)
    ph_omega_d, ph_period = _oscillation(ph_omega, ph_damping)

    yaw_coupling = n_p - g / v + n_r * alpha0
    dr_omega = _sqrt(n_beta - l_beta / l_p * yaw_coupling)
    dr_damping = (-y_beta - n_r) / (2.0 * dr_omega)
    dr_omega_d, dr_period = _oscillation(dr_omega, dr_damping)

    ratio = l_beta / n_beta
    spiral = (g / v * (ratio * n_r - l_r + l_p * pitch_angle * _RAD)) / (
        -l_p + ratio * yaw_coupling
    )

    return AircraftResult(
        mass=mass,
        weight=weight,
        stall_speed=math.sqrt(2.0 * weight / (rho * s * c.max_cl)),
        platform_speed=math.sqrt(2.0 * g * c.platform_height),
        min_drag_speed=(
            1.0 / (math.pi * wing.aspect_ratio) / cdp * (2.0 * weight / (rho * s)) ** 2
        )
        ** 0.25,
        tail_volume=tail_volume,
        fin_volume=fin_volume,
        downwash_slope=downwash_slope,
        cl=cl,
        cd=cd,
        cdp=cdp,
        cm=cm,
        lift_drag_wing=cl / cd_wings,
        lift_drag=cl / cd,
        neutral_point=neutral_point,
        lift=lift,
        drag=drag,
        excess_lift=lift / g - mass,
        roll_moment=wing.roll_moment + tail.roll_moment + fin.roll_moment,
        pitch_moment=wing.pitch_moment
        - wing.drag * c.cg_height
        + tail.pitch_moment
        + q * c.cowl_length * c.cowl_area * cowl_cm,
        yaw_moment=wing.yaw_moment + tail.yaw_moment + fin.yaw_moment,
        cl_alpha=cl_alpha,
        cl_elevator=cl_elevator,
        cd_alpha=cd_alpha,
        cm_alpha=cm_alpha,
        cm_elevator=cm_elevator,
        cm_q=cm_q,
        cm_alpha_dot=cm_alpha_dot,
        cy_beta=cy_beta,
        cy_rudder=cy_rudder,
        roll_beta=roll_beta,
        roll_rudder=roll_rudder,
        yaw_beta=yaw_beta,
        yaw_rudder=yaw_rudder,
        roll_p=roll_p,
        roll_r=roll_r,
        yaw_p=yaw_p,
        yaw_r=yaw_r,
        cy_p=cy_p,
        cy_r=cy_r,
        trim_mass=m,
        path_angle=path_angle,
        pitch_angle=pitch_angle,
        x_u=x_u,
        x_alpha=x_alpha,
        z_u=z_u,
        z_alpha=z_alpha,
        z_elevator=z_elevator,
        m_alpha=stiffness * cm_alpha,
        m_elevator=stiffness * cm_elevator,
        m_q=m_q,
        m_alpha_dot=m_alpha_dot,
        y_beta=y_beta,
        y_rudder=y_rudder,
        l_beta=l_beta,
        l_rudder=l_rudder,
        l_p=l_p,
        l_r=l_r,
        n_beta=n_beta,
        n_rudder=n_rudder,
        n_p=n_p,
        n_r=n_r,
        y_p=rho * b * s / (4.0 * m) * cy_p,
        y_r=rho * b * s / (4.0 * m) * cy_r,
        short_period_omega=sp_omega,
        short_period_damping=sp_damping,
        short_period_omega_d=sp_omega_d,
        short_period_period=sp_period,
        phugoid_omega=ph_omega,
        phugoid_damping=ph_damping,
        phugoid_omega_d=ph_omega_d,
        phugoid_period=ph_period,
        dutch_roll_omega=dr_omega,
        dutch_roll_damping=dr_damping,
        dutch_roll_omega_d=dr_omega_d,
        dutch_roll_period=dr_period,
        spiral_inverse_time=spiral,
        spiral_double_time=-math.log(2.0) / spiral,
        roll_inverse_time=-l_p,
    )
