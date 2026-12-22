"""平面形・桁・重量に関するシートとの対応。セル番地は excel_ で始まるファイルだけに書く。"""

from dataclasses import dataclass

import numpy as np

from aircraft.excel_io import (
    AIRCRAFT,
    DEFLECTION,
    FIN,
    FIN_AIRFOIL,
    FIRST_ROW,
    LAMINATES,
    PARAMETERS,
    SPAR,
    TAIL,
    WING,
)
from aircraft.planform import SectionTable, rib_geometry
from aircraft.spar import SparJoints, SparTube
from aircraft.weight import (
    AirfoilSize,
    MassProperties,
    RudderFinSpec,
    SecondarySpec,
)

WEIGHT = "機体重量(sht30)"
FIN_WITH_SPAR = "垂直尾翼(sht4)_通常"  # 桁を使う従来型の垂直尾翼。いまの設計では使わない
WING_AIRFOILS = ("主翼翼型1解析(sht10)", "主翼翼型2解析(sht11)")
TAIL_AIRFOIL = "水平翼型解析(sht12)"


def _column(book, sheet, letter, first, last):
    return book.block(sheet, f"{letter}{first}:{letter}{last}")[:, 0]


def read_section_table(book, sheet):
    """平面形の表（翼根から翼端までの7断面）。"""
    first, last = 6, 12
    columns = [_column(book, sheet, c, first, last) for c in "NOPQRS"]
    if sheet != WING and sheet != FIN:
        columns[5] = np.zeros(last - first + 1)  # 翼型は1種類
        columns[4] = np.ones(last - first + 1)
    return SectionTable(*columns)


def read_rib_geometry(book, sheet):
    table = read_section_table(book, sheet)
    n = lambda address: book.number(sheet, address)  # noqa: E731
    spacing = n("D30")
    options = {"both_sides": sheet not in (FIN, FIN_WITH_SPAR)}
    if sheet == WING:
        last = FIRST_ROW + int(n("D33"))
        options.update(offset=0.05, tip_station=n(f"E{last + 1}"))
    elif sheet == FIN:
        options.update(tip_station=table.position[-1] + spacing)
    return rib_geometry(table, spacing, n("D31"), **options)


PLANFORM_CELLS = {"area": "D4", "span": "D5", "aspect_ratio": "D6", "mac": "D7"}
PLANFORM_CENTROID = "D8"

RIB_COLUMNS = {
    "station": "E",
    "y": "F",
    "z": "G",
    "incidence": "I",
    "dihedral": "J",
    "elliptic_chord": "M",
    "chord": "P",
}


# ---------------------------------------------------------------- 桁


def read_spar_tubes(book):
    """0〜3番桁の SparTube と、桁の区切り SparJoints、CFRP の密度 [kg/m^3]。"""
    n = lambda address: book.number(SPAR, address)  # noqa: E731
    position = _column(book, SPAR, "M", 6, 14)
    knots = (("P", 6, 9), ("T", 8, 11), ("X", 10, 13), ("AB", 12, 14))
    tubes = []
    for k, (letter, first, last) in enumerate(knots):
        sheet, row = LAMINATES[k], 20 + k
        tubes.append(
            SparTube(
                inner_positions=tuple(position[first - 6 : last - 5]),
                inner_diameters=tuple(_column(book, SPAR, letter, first, last)),
                axis_ratio=n(f"D{row}"),
                plies=int(book.number(sheet, "I29")),
                full_plies=int(book.number(sheet, "I30")),
                ply_thickness=n("D28") if k == 0 else n("D27"),
                young_modulus=book.number(sheet, "I26"),
                shear_modulus=book.number(sheet, "I27"),
                strength=book.number(sheet, "D36") * 1e-3,
                weight_factor=n(f"AR{14 + 3 * k}"),
            )
        )
    joints = SparJoints(
        start=(n("M8"), n("M10"), n("M12")),
        end=(n("M9"), n("M11"), n("M13")),
        tip=n("M14"),
    )
    return tubes, joints, n("AR4")


SPAR_COLUMNS = {
    "outer_b": "F",
    "outer_a": "G",
    "inner_b": "H",
    "inner_a": "I",
    "young_modulus": "P",
    "shear_modulus": "Q",
    "strength": "AP",
    "weight": "BG",
}
SPAR_WEIGHT_CELLS = ("AR13", "AR16", "AR19", "AR22")
STRESS_COLUMNS = {"max_stress": "AR", "load": "AS", "load_factor": "AT"}


def read_bending(book, count):
    """リブごとの (曲げモーメント [N・m], 断面二次モーメント Ix [mm^4])。"""
    return book.column(DEFLECTION, "S", count), book.column(SPAR, "J", count)


@dataclass(frozen=True)
class DeflectionInput:
    spacing: float
    bending: np.ndarray
    torsion: np.ndarray
    load: np.ndarray
    strip_torque: np.ndarray
    shear: np.ndarray
    moment: np.ndarray
    torque: np.ndarray


def read_deflection_input(book):
    count = int(book.number(DEFLECTION, "D33")) + 1
    columns = (book.column(DEFLECTION, c, count) for c in "LMPQRST")
    return DeflectionInput(book.number(DEFLECTION, "D30"), *columns)


DEFLECTION_COLUMNS = {"deflection": "Y", "slope": "Z", "twist": "AA"}


# ---------------------------------------------------------------- 重量


def _airfoil_size(book, sheet):
    values = _column(book, sheet, "P", 13, 15)
    return AirfoilSize(*values)


def _densities(book):
    """(CFRP, 50倍発泡, ヒノキ, エスレン, スタイロIB) [kg/m^3]"""
    return _column(book, WEIGHT, "Y", 20, 24)


def read_wing_secondary(book, section):
    """主翼の (SecondarySpec, 翼型の寸法2つ, 区画ごとのその他の重量)。

    section はリブごとの区画の番号。0番翼だけリブの材料が違う。
    """
    n = lambda address: book.number(WING, address)  # noqa: E731
    cfrp, foam, hinoki, eslen, styrofoam = _densities(book)
    spec = SecondarySpec(
        rib_thickness=n("BP12"),
        planking_thickness=n("BP13"),
        stringer_count=n("BP14"),
        stringer_section=n("BP15"),
        cap_thickness=n("BP16"),
        cap_width=n("BP12"),
        trailing_width=n("BP17"),
        trailing_thickness=n("BP18"),
        glue_area=n("BP19"),
        glue_chord=n("BP20"),
        glue_span=n("BP21"),
        rib_density=np.where(section == 0, styrofoam, foam),
        planking_density=eslen,
        stringer_density=hinoki,
        cfrp_density=cfrp,
    )
    extras = (
        n("BG11") + n("BG12"),
        n("BG21") + n("BG22"),
        n("BG31") + n("BG32"),
        n("BK11") + n("BK12"),
    )
    return spec, tuple(_airfoil_size(book, s) for s in WING_AIRFOILS), extras


WING_WEIGHT_CELLS = {
    "center": "BG13",
    "first": "BG23",
    "second": "BG33",
    "third": "BK13",
    "listed_total": "BP26",
}
WING_RIB_WEIGHT_COLUMN = "CL"


def read_wing_shape(book, count):
    """変形後のリブ位置 (y, z) [m]。"""
    return book.column(WING, "AC", count), book.column(WING, "AD", count)


def read_tail_secondary(book, sheet=TAIL):
    """水平尾翼（または桁を使う垂直尾翼）の (SecondarySpec, 翼型の寸法)。"""
    n = lambda address: book.number(sheet, address)  # noqa: E731
    cfrp, foam, hinoki, eslen, _ = _densities(book)
    spec = SecondarySpec(
        rib_thickness=n("BL8"),
        planking_thickness=n("BL9"),
        stringer_count=n("BL10"),
        stringer_section=n("BL11"),
        cap_thickness=n("BL12"),
        cap_width=n("BL12"),  # シートは幅の代わりに厚さをもう一度掛けている
        trailing_width=n("BL13"),
        trailing_thickness=n("BL14"),
        glue_area=n("BL15"),
        glue_chord=n("BL16"),
        glue_span=n("BL17"),
        rib_density=foam,
        planking_density=eslen,
        stringer_density=hinoki,
        cfrp_density=cfrp,
    )
    airfoil = _airfoil_size(book, TAIL_AIRFOIL if sheet == TAIL else FIN_AIRFOIL)
    return spec, (airfoil, airfoil)


@dataclass(frozen=True)
class TailSparInput:
    inner_diameter: float  # [m]
    thickness: float  # [m]
    length: float  # [m]
    density: float  # [kg/m^3]
    overlap: float
    error: float  # [kg]


def read_tail_spar(book, sheet=TAIL):
    n = lambda address: book.number(sheet, address)  # noqa: E731
    return TailSparInput(
        n("BG20"), n("BG21"), n("D10"), n("BB35"), n("BG27"), n("BG25")
    )


TAIL_SPAR_CELL = "BG26"
TAIL_OTHER_CELL = "BG11"
TAIL_TOTAL_CELL = "BG12"
SECONDARY_COLUMNS = {
    "rib": "BJ",
    "planking": "BK",
    "stringer": "BL",
    "cap_strip": "BM",
    "trailing_edge": "BN",
    "glue": "BO",
}


def read_rudder_fin_spec(book):
    n = lambda address: book.number(FIN, address)  # noqa: E731
    cfrp, foam, hinoki, _, _ = _densities(book)
    return RudderFinSpec(
        airfoil_area=n("BL7"),
        thickness_ratio=n("BL9"),
        foam_ratio=n("BL10"),
        plate_thickness=n("BL11"),
        skin_density=cfrp,
        foam_density=foam,
        plate_density=hinoki,
    )


FIN_WEIGHT_CELLS = {"stabilizer": "BG4", "rudder": "BG6"}
FIN_EXTRA_CELLS = ("BG5", "BG7")
FIN_TOTAL_CELL = "BG12"
FIN_RUDDER_AREA_CELL = "D24"


def _mass_cells(letter, first_mass, first):
    """重量のセルと、重心から慣性乗積まで縦に並んだセルを MassProperties の順に返す。"""
    return [f"{letter}{first_mass}"] + [f"{letter}{first + i}" for i in range(9)]


MASS_CELLS = {
    "主翼": (WING, _mass_cells("BP", 26, 27)),
    "水平尾翼": (TAIL, _mass_cells("BL", 26, 27)),
    "垂直尾翼": (FIN, _mass_cells("BL", 26, 27)),
}


def read_mass_properties(book, part):
    sheet, cells = MASS_CELLS[part]
    return MassProperties(*(book.number(sheet, c) for c in cells))


AIRCRAFT_PARTS = ("主翼", "水平尾翼", "垂直尾翼", "胴体", "パイロット+その他")


def read_aircraft_parts(book):
    """全機の重心計算に使う5つの部品の MassProperties。"""
    return [
        MassProperties(*(book.number(WEIGHT, c) for c in _mass_cells(letter, 18, 19)))
        for letter in "PQRST"
    ]


AIRCRAFT_MASS_CELLS = dict(
    zip(MassProperties.__dataclass_fields__, [f"O{row}" for row in range(5, 15)])
)


@dataclass(frozen=True)
class WeightLine:
    """重量表の1行。測定値があれば測定値を、なければ推算値を使う。"""

    name: str
    estimated: float
    measured: float | None

    @property
    def used(self):
        return self.estimated if self.measured is None else self.measured


def read_weight_lines(book):
    lines = []
    for row in range(4, 34):
        values = [book.text(WEIGHT, f"{c}{row}") for c in "DE"]
        estimated, measured = (
            float(v) if isinstance(v, (int, float)) else None for v in values
        )
        name = str(book.text(WEIGHT, f"B{row}"))
        lines.append(WeightLine(name, estimated or 0.0, measured))
    return lines


WEIGHT_USED_COLUMN = "F"
WEIGHT_TOTAL_CELLS = ("D34", "F34")


def read_pilot_mass(book):
    return book.number(AIRCRAFT, "I5")


def read_temperature_and_pressure(book):
    """(気温 [℃], 気圧 [hPa])"""
    return book.number(PARAMETERS, "D8"), book.number(PARAMETERS, "D10")


def read_fin_bottom_height(book):
    return book.number(AIRCRAFT, "S34")
