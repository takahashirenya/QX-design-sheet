"""胴体の構造計算（胴体構造計算・胴体太端強度・上桁ねじり強度・胴体桁重量推算校正シート）。

胴体は、主翼0番桁から左右に出る横桁（パイプ）、それを受ける上桁（T字）、胴体桁を
つなぐ胴接、胴体桁の4種類の楕円パイプでできている。

座標系: x は0番桁から後方、y は左右、z は下方が正 [m]。断面の寸法は [mm]。
"""

import math
from dataclasses import dataclass

import numpy as np

from aircraft.laminate import laminate_stiffness, ply_stress
from aircraft.planform import round15


@dataclass(frozen=True)
class FuselageTube:
    inner_major: float  # 前端の内径（長軸）[mm]
    axis_ratio: float  # 内径の短軸/長軸 [-]
    taper: float  # 内径が細くなる割合 [mm/m]
    plies: float  # 全体の積層数。長軸側の厚さを決める
    plies_all_round: float  # 全周の積層数。短軸側の厚さを決める
    young: float  # ヤング率 [GPa]
    shear: float  # 横弾性係数 [GPa]


@dataclass(frozen=True)
class FuselageLayout:
    """接合点の位置。順に、0番桁、横桁の後端（T字）、胴体太端、胴接細端、胴体細端。"""

    x: tuple
    y: tuple
    z: tuple


@dataclass(frozen=True)
class FuselageSpec:
    layout: FuselageLayout
    pipe: FuselageTube
    tee: FuselageTube
    joint: FuselageTube
    joint_rear_taper: float  # 胴接の、胴体太端より後ろのテーパー [mm/m]
    body: FuselageTube
    ply_thickness: float  # [mm]
    spacing: float  # 計算点の間隔 [m]
    torsion_thickness: float  # ねじれ定数に使う板厚 [mm]。全断面で同じ値を使う
    density: float  # [kg/m^3]
    overlap: float  # 重なりしろ係数 [-]
    joint_count: float
    joint_mass: float  # 接合点1か所の強化積層 [kg]


@dataclass(frozen=True)
class FuselageStructure:
    """計算点ごとの値と重量。"""

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    outer_major: np.ndarray  # 外径の長半軸 [mm]
    outer_minor: np.ndarray
    inner_major: np.ndarray
    inner_minor: np.ndarray
    ix: np.ndarray  # 断面二次モーメント [mm^4]
    iy: np.ndarray
    enclosed_area: np.ndarray  # [mm^2]
    torsion_constant: np.ndarray  # [mm^4]
    bending_stiffness: np.ndarray  # EIx [N・m^2]
    torsional_stiffness: np.ndarray  # GJ [N・m^2]
    station_mass: np.ndarray  # 計算点ごとの重量 [kg]。横桁は片側1本分
    pipe_mass: float  # 横桁2本 [kg]
    tee_mass: float
    joint_mass: float
    body_mass: float
    connection_mass: float  # 胴体接合（横桁・上桁・胴接・強化積層）[kg]
    total_mass: float
    cg_x: float
    cg_z: float
    ixx: float  # [kg・m^2]
    iyy: float
    izz: float
    ixz: float


def _line(x, y):
    slope, intercept = np.polyfit(x, y, 1)
    return lambda at: slope * at + intercept


def _ellipse_area(tube_outer, tube_inner):
    return math.pi * (tube_outer[0] * tube_outer[1] - tube_inner[0] * tube_inner[1]) / 4


def _mean_to_next(values):
    """次の点との平均。次の点で部材が終わっているときは、その点の値をそのまま使う。"""
    following = np.append(values[1:], np.nan)
    return np.where(np.isnan(following), values, (values + following) / 2.0)


def fuselage_structure(spec):
    """胴体全体の断面性能・重量・慣性モーメントを求める。

    Excelの結果に合わせて残した点
    - 横桁は左右2本あるが、重心と慣性モーメントには1本分しか入れていない。
    - 胴接がある区間の弾性係数は、胴接と胴体の平均とする。
    """
    layout, t = spec.layout, spec.ply_thickness
    x0, x_tee, x_front, x_joint_end, x_end = layout.x
    count = round((x_end - x0) / spec.spacing) + 1
    x = np.array([round15(i * spec.spacing) for i in range(count)])

    lines_y = [_line(layout.x[i : i + 2], layout.y[i : i + 2]) for i in range(4)]
    lines_z = [_line(layout.x[i : i + 2], layout.z[i : i + 2]) for i in range(4)]
    ahead, rear = x <= x_tee, x >= x_joint_end
    y = np.select([ahead, ~rear], [lines_y[0](x), lines_y[2](x)], lines_y[3](x))
    z = np.select(
        [ahead, x < x_front, ~rear],
        [lines_z[0](x), lines_z[2](x), lines_z[1](x)],
        lines_z[3](x),
    )

    def sections(tube, inner_major, where):
        """部材ごとの外径と内径（長軸, 短軸）。部材がない位置は nan。"""
        major = np.where(where, inner_major, np.nan)
        inner = np.array([major, major * tube.axis_ratio])
        wall = 2.0 * t * np.array([[tube.plies], [tube.plies_all_round]])
        return inner + wall, inner

    joint = spec.joint
    joint_x = layout.x[1:4]
    middle = joint.inner_major - joint.taper * (x_front - x_tee)
    joint_major = (
        joint.inner_major,
        middle,
        middle - spec.joint_rear_taper * (x_joint_end - x_front),
    )
    parts = [
        sections(spec.pipe, spec.pipe.inner_major - spec.pipe.taper * (x - x0), ahead),
        sections(spec.tee, spec.tee.inner_major, x == x_tee),
        # 途中でテーパーが変わる胴接は、3点を通る直線（最小二乗法）で近似する
        sections(joint, _line(joint_x, joint_major)(x), (x >= x_tee) & ~rear),
        sections(
            spec.body,
            spec.body.inner_major - spec.body.taper * (x - x_front),
            x > x_front,
        ),
    ]
    # 部材が重なる位置では、外径も内径も大きいほうを使う
    outer = np.nanmax([part[0] for part in parts], axis=0) / 2.0
    inner = np.nanmax([part[1] for part in parts], axis=0) / 2.0
    ix = math.pi / 4.0 * (outer[0] * outer[1] ** 3 - inner[0] * inner[1] ** 3)
    iy = math.pi / 4.0 * (outer[0] ** 3 * outer[1] - inner[0] ** 3 * inner[1])
    enclosed = math.pi * (outer[0] + inner[0]) / 2.0 * (outer[1] + inner[1]) / 2.0
    b, a = outer
    perimeter = math.pi * (3.0 * (b + a) - np.sqrt((b + 3.0 * a) * (3.0 * b + a)))
    torsion = 4.0 * enclosed**2 * spec.torsion_thickness / perimeter

    def elasticity(name):
        pipe, tee, body = (getattr(p, name) for p in (spec.pipe, joint, spec.body))
        return np.select(
            [x < x_tee, x < x_front, ~rear], [pipe, tee, (tee + body) / 2.0], body
        )

    # 体積 [m^3]。上桁は左右方向のパイプで、x方向には1点にまとめる
    step = np.append(np.diff(x), 0.0)
    areas = [_ellipse_area(*part) * 1e-6 for part in parts]
    next_y = np.append(y[1:], y[-1])
    volumes = [
        _mean_to_next(areas[0]) * step,
        areas[1] * (y - next_y) * 2.0,
        _mean_to_next(areas[2]) * step,
        _mean_to_next(areas[3]) * step,
    ]
    masses = [np.nan_to_num(v) * spec.density for v in volumes]
    station_mass = np.sum(masses, axis=0)
    pipe, tee, joint_mass, body = (float(m.sum()) * spec.overlap for m in masses)
    pipe *= 2.0
    connection = pipe + tee + joint_mass + spec.joint_count * spec.joint_mass
    total = float(station_mass.sum())
    return FuselageStructure(
        x=x,
        y=y,
        z=z,
        outer_major=outer[0],
        outer_minor=outer[1],
        inner_major=inner[0],
        inner_minor=inner[1],
        ix=ix,
        iy=iy,
        enclosed_area=enclosed,
        torsion_constant=torsion,
        bending_stiffness=elasticity("young") * ix * 1e-3,
        torsional_stiffness=elasticity("shear") * torsion * 1e-3,
        station_mass=station_mass,
        pipe_mass=pipe,
        tee_mass=tee,
        joint_mass=joint_mass,
        body_mass=body,
        connection_mass=connection,
        total_mass=connection + body,
        cg_x=float(np.sum(station_mass * x)) / total,
        cg_z=float(np.sum(station_mass * z)) / total,
        ixx=float(np.sum(station_mass * z * z)),
        iyy=float(np.sum(station_mass * (z * z + x * x))),
        izz=float(np.sum(station_mass * x * x)),
        ixz=float(np.sum(station_mass * x * z)),
    )


# ---------------------------------------------------------------- 強度


@dataclass(frozen=True)
class TubeStrength:
    section_modulus: float  # [mm^3]
    bending_stiffness: float  # シートの「曲げ剛性EI」
    torsional_stiffness: float  # シートの「ねじり剛性GJ」
    stress: np.ndarray  # 層ごとの (σL, σT, τLT) [GPa]。形は (3, 層数)
    ratio: np.ndarray  # 材料強度/応力。1未満の層は壊れる
    margin: float  # 安全余裕（最小の比 − 安全率）


def _strength_ratio(material, stress):
    s_l, s_t, s_lt = stress
    with np.errstate(divide="ignore"):
        return np.array(
            [
                np.where(
                    s_l > 0.0,
                    material.strength_l_tension / s_l,
                    material.strength_l_compression / s_l,
                ),
                np.where(
                    s_t > 0.0,
                    material.strength_t_tension / s_t,
                    material.strength_t_compression / s_t,
                ),
                material.strength_shear / np.abs(s_lt),
            ]
        )


def _ply_result(material, angles, stiffness, strain, counted):
    """各層の、板厚中心から遠いほうの面での応力と、強度との比。"""
    n = len(angles)
    faces = material.thickness * (np.arange(n + 1) - n / 2.0)
    number = np.arange(1, n + 1)
    z = np.where(number < n / 2.0, faces[:-1], faces[1:])
    theta = np.radians(np.asarray(angles, dtype=float))
    stress = np.array(ply_stress(theta, stiffness, strain, z))[:, :counted]
    return stress, _strength_ratio(material, stress)


def _round_tube(outer, inner):
    """円管の断面二次モーメント [mm^4]。径は直径 [mm]。"""
    return math.pi * (outer**4 - inner**4) / 64.0


def fuselage_bending_strength(
    material, angles, outer, inner, bending, safety, counted=None
):
    """胴体桁太端の曲げ強度（胴体太端強度シート）。

    outer, inner: 直径 [mm]、bending: 曲げモーメント [N・m]、safety: 安全率。
    counted: 剛性と強度の計算に数える層の数。シートは8層のうち7層しか数えていない。
    そのほか、Excelの結果に合わせて残した点
    - 曲げ剛性には、断面二次モーメントではなく断面係数を使っている。
    - 周方向にも、軸方向と逆向きで同じ大きさの曲げ応力がはたらくとしている。

    シートは壊れる層の比を文字で表示し、安全余裕の最小値から除いてしまう。ここでは
    壊れる層も比に含めるので、余裕は負になる。壊れる層がなければExcelと同じ値になる。
    """
    stiffness = laminate_stiffness(material, angles, counted)
    modulus = _round_tube(outer, inner) / (outer / 2.0)
    rigidity = modulus * 1e-9 * stiffness.ex * 1e9
    polar = 2.0 * _round_tube(outer, inner)
    extreme = bending / (modulus * 1e-9) / (stiffness.ex * 1e9)
    curvature = bending / rigidity
    strain = np.array([-extreme, extreme, 0.0, -curvature, -curvature, 0.0])
    stress, ratio = _ply_result(material, angles, stiffness, strain, counted)
    return TubeStrength(
        section_modulus=modulus,
        bending_stiffness=rigidity,
        torsional_stiffness=2.0 * polar * 1e-12 * stiffness.gxy * 1e9,
        stress=stress,
        ratio=ratio,
        margin=float(ratio.min()) - safety,
    )


def tee_torsion_strength(material, angles, outer, inner, torque, safety):
    """上桁（T字）のねじり強度（「上桁（真円）_ねじり強度」シート）。

    outer, inner: 直径 [mm]、torque: ねじりモーメント [N・m]。

    シートは胴接の積層角への参照が壊れて（#REF!）計算できない。式は同じにし、積層角は
    胴接積層構成シートの全層を使う。安全余裕からは安全率を引く。シートで引いている
    最大せん断応力のセルも参照が壊れており、単位も合わないため使わない。
    """
    stiffness = laminate_stiffness(material, angles)
    area_moment = _round_tube(outer, inner)
    polar = 2.0 * area_moment
    stress = torque * (outer / 2.0) / polar * 1e9  # 表面のせん断応力 [Pa]
    a66 = stiffness.a[5]
    shear_modulus = a66 / stiffness.thickness  # 等価せん断弾性率 Geq [Pa]
    strain = np.array(
        [
            0.0,
            0.0,
            stress / (stiffness.gxy * 1e9),
            0.0,
            0.0,
            torque / (polar * 1e-12 * shear_modulus),
        ]
    )
    plies, ratio = _ply_result(material, angles, stiffness, strain, None)
    return TubeStrength(
        section_modulus=area_moment / (outer / 2.0),
        bending_stiffness=area_moment * 1e-12 * stiffness.ex * 1e9,
        torsional_stiffness=polar * 1e-12 * stiffness.gxy * 1e9,
        stress=plies,
        ratio=ratio,
        margin=float(ratio.min()) - safety,
    )


# ---------------------------------------------------------------- 重量推算の校正


@dataclass(frozen=True)
class TubeCalibration:
    estimated_mass: float  # 推算した桁重量 [kg]
    density: float  # 実測重量から求めた密度 [kg/m^3]


def calibrate_density(
    thick_end, thin_end, length, plies_all_round, plies_band, ply_thickness,
    density, measured_masses,
):
    """テーパー付き楕円桁の実測重量から、CFRPの密度を逆算する。

    thick_end, thin_end: 内径の (縦軸, 横軸) [mm]、length [mm]、
    plies_all_round, plies_band: 全周とオビの積層数、measured_masses: 実測値 [kg]。

    オビの厚さは、太端では縦軸、細端では横軸に足している（シートのまま）。
    """
    around = 2.0 * ply_thickness * plies_all_round
    both = 2.0 * ply_thickness * (plies_all_round + plies_band)
    inner = [(p + q) / 2.0 for p, q in zip(thick_end, thin_end)]
    outer = [
        (thick_end[0] + both + thin_end[0] + around) / 2.0,
        (thick_end[1] + around + thin_end[1] + both) / 2.0,
    ]
    area = math.pi / 4.0 * (outer[0] * outer[1] - inner[0] * inner[1])
    volume = area * length * 1e-9  # [m^3]
    mean = sum(measured_masses) / len(measured_masses)
    return TubeCalibration(volume * density, mean / volume)
