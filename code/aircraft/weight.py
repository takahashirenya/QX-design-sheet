"""翼の二次構造の重量と、機体全体の重量・重心・慣性モーメント。

二次構造は、コード長1mの翼型の寸法を縮尺して、リブごとに次のリブまでの分を足す。
座標系: x 後方、y 右翼側、z 上方が正。長さは [m]、重量は [kg]、慣性モーメントは [kg・m^2]。
"""

import math
from dataclasses import dataclass

import numpy as np

from aircraft.planform import round15


@dataclass(frozen=True)
class AirfoilSize:
    """コード長1mの翼型の寸法（翼型解析シートの「翼形状計算」の結果）。"""

    planking: float  # プランクの長さ [m]
    cap_strip: float  # リブ材の長さ [m]
    area: float  # リブの面積 [m^2]


@dataclass(frozen=True)
class SecondarySpec:
    """二次構造の材料と寸法。密度は [kg/m^3]。"""

    rib_thickness: float  # [m]
    planking_thickness: float  # [m]
    stringer_count: float
    stringer_section: float  # 縦通材1本の断面積 [m^2]
    cap_thickness: float  # リブ材の厚さ [m]
    cap_width: float  # リブ材の幅 [m]
    trailing_width: float  # 後縁材の幅 [m]
    trailing_thickness: float  # [m]
    glue_area: float  # 接着剤のうちコード長の2乗に比例する分 [kg/m^2]
    glue_chord: float  # コード長に比例する分 [kg/m]
    glue_span: float  # 翼幅に比例する分 [kg/m]
    rib_density: float
    planking_density: float
    stringer_density: float
    cfrp_density: float  # リブ材と後縁材


@dataclass(frozen=True)
class SecondaryWeight:
    """リブごとの二次構造の重量 [kg]。"""

    rib: np.ndarray
    planking: np.ndarray
    stringer: np.ndarray
    cap_strip: np.ndarray
    trailing_edge: np.ndarray
    glue: np.ndarray

    def items(self):
        return (
            self.rib,
            self.planking,
            self.stringer,
            self.cap_strip,
            self.trailing_edge,
            self.glue,
        )

    @property
    def total(self):
        return sum(self.items())


def secondary_weight(ribs, spec, airfoils):
    """二次構造の重量。airfoils は翼型1と翼型2の AirfoilSize。

    ribs は planform.rib_geometry の結果。spec の rib_density は、リブごとの配列でもよい。
    """
    c = ribs.chord
    first, second = airfoils

    def mixed(name):
        return ribs.mix1 * getattr(first, name) + ribs.mix2 * getattr(second, name)

    s = spec
    along, projected = ribs.station_width, ribs.y_width
    return SecondaryWeight(
        rib=mixed("area") * c * c * s.rib_thickness * s.rib_density,
        planking=mixed("planking")
        * s.planking_thickness
        * c
        * along
        * s.planking_density,
        stringer=s.stringer_section * s.stringer_count * along * s.stringer_density,
        cap_strip=mixed("cap_strip")
        * s.cap_thickness
        * c
        * s.cap_width
        * s.cfrp_density,
        trailing_edge=s.trailing_width
        * s.trailing_thickness
        * 2.0
        * projected
        * s.cfrp_density,
        glue=s.glue_area * c * c + s.glue_chord * c + s.glue_span * projected,
    )


@dataclass(frozen=True)
class MassProperties:
    """部品または機体の重量・重心・重心まわりの慣性モーメント。"""

    mass: float
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    ixx: float = 0.0
    iyy: float = 0.0
    izz: float = 0.0
    ixy: float = 0.0
    iyz: float = 0.0
    ixz: float = 0.0


def wing_mass_properties(rib_weight, y, z, mass, x=0.0, height=0.0, about=None):
    """左右対称な翼の重心と慣性モーメント。

    rib_weight: 右翼のリブごとの重量 [kg]、y, z: リブの位置 [m]（翼根の桁が原点）。
    mass: 部品としての重量 [kg]。リブごとの重量の合計とは別に与える。
    x, height: 翼根の桁の位置 [m]。
    about: 慣性モーメントを測る高さ z [m]。省略すると重心の高さ。
    """
    w = np.asarray(rib_weight)
    y, z = np.asarray(y), np.asarray(z)
    center = float(np.sum(z * w) / np.sum(w))
    dz = z - (center if about is None else about)
    iyy = 2.0 * float(np.sum(dz * dz * w))
    izz = 2.0 * float(np.sum(y * y * w))
    return MassProperties(
        mass=mass, x=x, z=height + center, ixx=iyy + izz, iyy=iyy, izz=izz
    )


def fin_mass_properties(rib_weight, y, mass, x, bottom):
    """垂直尾翼の重心と慣性モーメント。bottom は下端の高さ [m]。

    シートは慣性モーメントを、重心ではなく下端まわりで求めて2倍し、垂直方向の距離から
    Ixx と Izz を出している（正しくは Ixx と Iyy）。Excelに合わせてそのまま残した。
    """
    w = np.asarray(rib_weight)
    center = float(np.sum(y * w) / np.sum(w))
    inertia = 2.0 * float(np.sum(y * y * w))
    return MassProperties(mass=mass, x=x, z=bottom + center, ixx=inertia, izz=inertia)


def combine(parts):
    """部品をまとめた機体全体の重心と慣性モーメント。"""
    values = {
        name: np.array([getattr(p, name) for p in parts])
        for name in MassProperties.__dataclass_fields__
    }
    m = values["mass"]
    total = float(m.sum())
    center = [float(np.sum(m * values[axis])) / total for axis in "xyz"]
    dx, dy, dz = (values[axis] - c for axis, c in zip("xyz", center))

    def add(name, distance):
        return float(np.sum(values[name] + m * distance))

    return MassProperties(
        mass=total,
        x=center[0],
        y=center[1],
        z=center[2],
        ixx=add("ixx", dy * dy + dz * dz),
        iyy=add("iyy", dx * dx + dz * dz),
        izz=add("izz", dx * dx + dy * dy),
        ixy=add("ixy", -dx * dy),
        iyz=add("iyz", -dy * dz),
        ixz=add("ixz", -dx * dz),
    )


def tube_weight(inner_diameter, thickness, length, density, overlap=1.0, error=0.0):
    """円管の重量 [kg]。overlap は積層の重なりしろの係数、error は実測との差 [kg]。"""
    outer = inner_diameter + 2.0 * thickness
    section = math.pi * (outer * outer - inner_diameter * inner_diameter) / 4.0
    return section * length * overlap * density + error


@dataclass(frozen=True)
class WingWeights:
    """主翼の区画ごとの重量 [kg]。1〜3番は片側1枚分、0番は左右を通した1枚分。"""

    center: float
    first: float
    second: float
    third: float
    per_rib: np.ndarray  # 桁と二次構造を足したリブごとの重量（右翼）

    @property
    def listed_total(self):
        """主翼シートの「重量」の値。3番翼が参照先の誤りで入っていない。"""
        return self.center + 2.0 * (self.first + self.second)


CENTER_RIBS_COUNTED = 3


def section_numbers(count, spacing, joint_starts):
    """リブの番号から、どの区画（0〜3番翼）に属するかを決める。"""
    bounds = [round15(start / spacing) for start in joint_starts]
    return np.searchsorted(bounds, np.arange(count), side="right")


def wing_weights(section, spars, secondary, extras, center_ribs=CENTER_RIBS_COUNTED):
    """主翼の区画ごとの重量。

    section: リブごとの区画の番号、spars: spar.SparTable、
    secondary: リブごとの SecondaryWeight、
    extras: 区画0〜3の、ねじり止めとその他の重量の合計 [kg]。

    Excelに合わせて残した点
    - 0番翼の二次構造は、リブが何枚あっても内側の3枚分しか足さない（center_ribs）。
    - リブごとの重量に、3番翼のリブ材・後縁材・接着剤が入らない。
    """
    total = secondary.total
    counted = [total[section == k].sum() for k in range(4)]
    counted[0] = 2.0 * total[section == 0][:center_ribs].sum()
    parts = [
        spars.tube_weight(k) + float(counted[k]) + extras[k] for k in range(4)
    ]
    omitted = secondary.cap_strip + secondary.trailing_edge + secondary.glue
    per_rib = spars.weight + total - np.where(section == 3, omitted, 0.0)
    return WingWeights(*parts, per_rib=per_rib)


@dataclass(frozen=True)
class RudderFinSpec:
    """桁を使わず、D-BOX の安定板と舵面で作る垂直尾翼の材料。"""

    airfoil_area: float  # コード長1mの翼型の断面積 [m^2]
    thickness_ratio: float  # 翼厚 [%]
    foam_ratio: float  # 舵面の肉抜き後に残る割合
    plate_thickness: float  # 舵面の板厚 [m]
    skin_density: float  # 安定板（CFRP）[kg/m^3]
    foam_density: float
    plate_density: float


@dataclass(frozen=True)
class RudderFinWeight:
    stabilizer: np.ndarray  # 安定板。リブごと [kg]
    rudder: np.ndarray  # 舵面。リブごと [kg]
    rudder_area: float  # 舵面積 [m^2]

    @property
    def per_rib(self):
        return self.stabilizer + self.rudder


def rudder_fin_weight(ribs, sections, spacing, spec):
    """垂直尾翼の重量。sections はリブごとの control_surface.dbox_section の結果。"""
    c = ribs.chord
    skin = np.array([d.area for d in sections])
    enclosed = np.array([d.enclosed_area for d in sections])
    control = c * np.array([d.control_ratio for d in sections])
    # シートは翼端の1区間も、翼端と同じ大きさで続くとみなす（断面積だけは0へ減る）
    skin_mean = (skin + np.append(skin[1:], 0.0)) / 2.0
    area = float(
        np.sum((control + np.append(control[1:], control[-1])) * spacing * 0.5)
    )
    foam = (c * c * spec.airfoil_area - enclosed) * ribs.y_width * spec.foam_ratio
    plate = (
        c * spec.thickness_ratio * 0.01 * spec.plate_thickness * ribs.y_width
    )
    return RudderFinWeight(
        stabilizer=skin_mean * spacing * spec.skin_density,
        rudder=foam * spec.foam_density + plate * spec.plate_density,
        rudder_area=area,
    )
