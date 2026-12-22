"""主翼の桁（スパー寸法シート）と、曲げ・ねじれの強度（たわみ・ねじりシート）。

桁は内側から0番・1番・2番・3番の4本で、隣どうしを差し込んでつなぐ。断面は楕円パイプ。
b は長軸（翼の上下方向）、a は短軸。直径と厚さは [mm]、翼幅方向の位置は [m]。
"""

import math
from dataclasses import dataclass

import numpy as np

from aircraft.planform import round15

MISREFERENCE = 36  # 直す前のブックで、3番桁のヤング率が誤って参照しているリブまでの枚数


@dataclass(frozen=True)
class SparTube:
    """1本の桁。inner_positions と inner_diameters で長軸内径の折れ線を表す。"""

    inner_positions: tuple  # [m]
    inner_diameters: tuple  # 長軸内径 [mm]
    axis_ratio: float  # 短軸/長軸
    plies: int  # 積層数（長軸側。帯を含む）
    full_plies: int  # 全周に巻く積層数（短軸側）
    ply_thickness: float  # [mm]
    young_modulus: float  # [GPa]
    shear_modulus: float  # [GPa]
    strength: float  # 破断合応力 [N/mm]（圧縮なので負）
    weight_factor: float  # 推算重量に掛ける実測との比

    def inner(self, position):
        """長軸内径 [mm]。折れ線の外側は、端の区間の直線を延ばす。"""
        x, d = np.asarray(self.inner_positions), np.asarray(self.inner_diameters)
        inside = np.asarray(position)[:, None] < x[1:]
        k = np.where(inside.any(axis=1), inside.argmax(axis=1), len(x) - 2)
        slope = (d[k + 1] - d[k]) / (x[k + 1] - x[k])
        return d[k] + slope * (position - x[k])


@dataclass(frozen=True)
class SparJoints:
    """桁の区切り [m]。start は外側の桁が始まる位置、end は内側の桁が終わる位置。"""

    start: tuple  # 0-1, 1-2, 2-3 接合の始まり
    end: tuple  # 同じ接合の終わり
    tip: float  # 3番の翼端


@dataclass(frozen=True)
class SparTable:
    """リブごとの桁の値。number は桁番号 0〜3、joint は接合部なら True。"""

    number: np.ndarray  # 内側の桁の番号
    joint: np.ndarray
    outer_b: np.ndarray  # 長半軸 [mm]
    outer_a: np.ndarray  # 短半軸 [mm]
    inner_b: np.ndarray
    inner_a: np.ndarray
    young_modulus: np.ndarray  # [GPa]
    shear_modulus: np.ndarray  # [GPa]
    strength: np.ndarray  # 破断合応力 [N/mm]
    areas: np.ndarray  # 桁ごとの断面積 [mm^2]、形は (4, リブ数)
    weights: np.ndarray  # 桁ごとの、次のリブまでの重量 [kg]、形は (4, リブ数)

    @property
    def weight(self):
        """リブごとの桁の重量 [kg]"""
        return self.weights.sum(axis=0)

    def tube_weight(self, number):
        """桁1本の重量 [kg]。0番は左右を通した1本分。"""
        total = float(self.weights[number].sum())
        return 2.0 * total if number == 0 else total


def spar_table(tubes, joints, station, tip_station, density, misreferenced=False):
    """リブ位置 station [m] ごとの桁の寸法・材料・重量を求める。

    density は CFRP の密度 [kg/m^3]、tip_station は最も外側のリブの外側の端 [m]。

    misreferenced は、直す前の移植元ブックと比べるときだけ True にする。3番桁の
    ヤング率が、36枚内側のリブの外径短半軸の数値を [GPa] とみなした値になる。

    Excelに合わせて残した点: 3番桁の破断合応力に、2番桁の値を使う。
    """
    x = np.array([round15(value) for value in station])
    start, end = joints.start, joints.end
    first = (0.0, *start)
    last = (*end, joints.tip)
    inside = [x < end[0]]
    inside += [(x >= start[k]) & (x < end[k + 1]) for k in range(2)]
    inside.append((x >= start[2]) & (x <= joints.tip))
    inside = np.array(inside)

    outer_b, outer_a, inner_b, inner_a = np.full((4, 4, len(x)), np.nan)
    for k, tube in enumerate(tubes):
        on = inside[k]
        inner_b[k, on] = tube.inner(x[on])
        inner_a[k, on] = inner_b[k, on] * tube.axis_ratio
        outer_b[k, on] = inner_b[k, on] + 2.0 * tube.ply_thickness * tube.plies
        outer_a[k, on] = inner_a[k, on] + 2.0 * tube.ply_thickness * tube.full_plies
    areas = np.nan_to_num(math.pi * (outer_b * outer_a - inner_b * inner_a) / 4.0)

    number = np.searchsorted(start, x, side="right")
    joint = np.zeros(len(x), dtype=bool)
    for k in range(3):
        overlap = (x >= start[k]) & (x < end[k])
        joint |= overlap
        number = np.where(overlap, k, number)

    def by_spar(values):
        """接合部では、内側と外側の桁の平均をとる。"""
        values = np.asarray(values, dtype=float)
        outer = np.minimum(number + 1, 3)
        return np.where(joint, (values[number] + values[outer]) / 2.0, values[number])

    young = by_spar([t.young_modulus for t in tubes])
    shear = by_spar([t.shear_modulus for t in tubes])
    strengths = [t.strength for t in tubes]
    strength = by_spar([*strengths[:3], strengths[2]])
    beyond = x >= joints.tip
    shear = np.where(beyond, 0.0, shear)

    radius_a = np.nanmax(outer_a, axis=0) / 2.0
    if misreferenced:
        third = np.flatnonzero((number == 3) & ~joint)
        young[third] = radius_a[third - MISREFERENCE]
    young = np.where(beyond, 0.0, young)

    widths = np.diff(np.append(x, tip_station))
    following = np.hstack([areas[:, 1:], np.zeros((4, 1))])
    exists = np.hstack([inside[:, 1:], np.zeros((4, 1), dtype=bool)])
    # 次のリブにその桁が無ければ、いまのリブの断面積だけを使う（AVERAGE が空白を除くため）
    mean = np.where(exists, (areas + following) / 2.0, areas)
    volumes = np.zeros_like(areas)
    for k, tube in enumerate(tubes):
        low = -math.inf if k == 0 else first[k]
        on = (x > low) & (x < last[k])
        volumes[k, on] = mean[k, on] * 1e-6 * widths[on] * density * tube.weight_factor
    return SparTable(
        number=number,
        joint=joint,
        outer_b=np.nanmax(outer_b, axis=0) / 2.0,
        outer_a=radius_a,
        inner_b=np.nanmin(inner_b, axis=0) / 2.0,
        inner_a=np.nanmin(inner_a, axis=0) / 2.0,
        young_modulus=young,
        shear_modulus=shear,
        strength=strength,
        areas=areas,
        weights=volumes,
    )


@dataclass(frozen=True)
class SparStress:
    """翼の曲げモーメントによる桁の応力と余裕。リブごと。"""

    max_stress: np.ndarray  # 板厚中央での最大曲げ応力（圧縮側）[N/mm^2]
    load: np.ndarray  # 合応力 [N/mm]
    load_factor: np.ndarray  # 破断荷重倍数（破断合応力/合応力）


def spar_stress(table, moment, second_moment):
    """曲げモーメント [N・m] と断面二次モーメント Ix [mm^4] から余裕を求める。"""
    middle = (table.outer_b + table.inner_b) / 2.0
    stress = -np.asarray(moment) * 1e3 * middle / second_moment
    load = stress * (table.outer_b - table.inner_b)
    with np.errstate(divide="ignore"):
        factor = table.strength / load
    return SparStress(max_stress=stress, load=load, load_factor=factor)


@dataclass(frozen=True)
class WingDeflection:
    """片翼のたわみ。各配列はリブごとで、翼根を固定とする。"""

    deflection: np.ndarray  # [m]
    slope: np.ndarray  # たわみ角 [rad]
    twist: np.ndarray  # ねじれ角 [deg]


def deflect(
    spacing, bending, torsion, load, strip_torque, shear, moment, torque
):
    """リブ間ごとの片持ち梁の変形を翼根から積み上げる（たわみ・ねじりシートの式）。

    spacing: リブ間隔 [m]、bending: EI [N・m^2]、torsion: GJ [N・m^2]、
    load: リブ間にかかる正味の荷重 [N]、strip_torque: リブ間の空力トルク [N・m]、
    shear, moment, torque: リブ位置の断面力。

    2次の項の係数は一般的な片持ち梁の式と少し違うが、シートの式のまま使う。
    """
    h = spacing / 2.0
    # 翼端のリブの外側には区間がない（EI・GJ も0になっている）ので使わない
    bending, torsion, load, strip_torque, shear, moment, torque = (
        np.asarray(v)[:-1]
        for v in (bending, torsion, load, strip_torque, shear, moment, torque)
    )
    delta = (
        load * h**3 / (3.0 * bending)
        + load * h**2 / (2.0 * bending) * h
        + shear * spacing**2 / (3.0 * bending)
        + moment * spacing**2 / (2.0 * bending)
    )
    d_slope = (
        load * h**2 / (2.0 * bending)
        + moment * spacing / bending
        + shear * spacing**2 / (2.0 * bending)
    )
    d_twist = np.degrees(strip_torque * h / torsion + torque * spacing / torsion)

    def accumulate(steps):
        return np.concatenate([[0.0], np.cumsum(steps)])

    slope = accumulate(d_slope)
    return WingDeflection(
        deflection=accumulate(delta + slope[:-1] * spacing),
        slope=slope,
        twist=accumulate(d_twist),
    )
