"""胴体・カウル・概念設計のシートとの対応。セル番地は excel_ で始まるファイルだけに書く。"""

import numpy as np

from aircraft.cowl import CowlSpec
from aircraft.excel_io import read_laminate
from aircraft.fuselage import FuselageLayout, FuselageSpec, FuselageTube
from aircraft.laminate import PlyMaterial

FUSELAGE = "胴体構造計算(sht17)"
TEE_STRENGTH = "上桁（真円）_ねじり強度"
END_STRENGTH = "胴体太端強度"
CALIBRATION = "胴体桁重量推算校正"
CONCEPT = "概念設計"
COWL = "カウル(sht18)"
JOINT_LAMINATE = "胴接積層構成(sht27)"

FUSELAGE_COLUMNS = {
    "x": "E",
    "y": "F",
    "z": "G",
    "outer_major": "H",
    "outer_minor": "I",
    "inner_major": "J",
    "inner_minor": "K",
    "ix": "L",
    "iy": "M",
    "torsion_constant": "N",
    "enclosed_area": "P",
    "bending_stiffness": "T",
    "torsional_stiffness": "U",
    "station_mass": "BF",
}
FUSELAGE_CELLS = {
    "pipe_mass": "AC14",
    "tee_mass": "AC17",
    "joint_mass": "AC20",
    "body_mass": "AC23",
    "connection_mass": "AC29",
    "total_mass": "AC31",
    "cg_x": "AH15",
    "cg_z": "AH17",
    "ixx": "AH18",
    "iyy": "AH19",
    "izz": "AH20",
    "ixz": "AH23",
}


def read_fuselage(book):
    n = lambda address: book.number(FUSELAGE, address)  # noqa: E731

    def tube(row, inner, ratio):
        return FuselageTube(n(inner), n(ratio), *(n(f"{c}{row}") for c in "FCDGH"))

    return FuselageSpec(
        layout=FuselageLayout(
            *(tuple(n(f"{c}{row}") for row in range(6, 11)) for c in "MNO")
        ),
        pipe=tube(6, "R6", "D20"),
        tee=tube(7, "V7", "D19"),
        joint=tube(8, "Z7", "D19"),
        joint_rear_taper=3.0 / 0.35,  # Z9 の数式に直接書かれている値
        body=tube(9, "AD8", "D19"),
        ply_thickness=n("D27"),
        spacing=n("D30"),
        torsion_thickness=book.number(TEE_STRENGTH, "S3"),
        density=n("AR4"),
        overlap=n("AC26"),
        joint_count=n("AC27"),
        joint_mass=n("AC28"),
    )


def _strength_material(book, sheet):
    v = [book.number(sheet, f"H{row}") for row in range(5, 15)]
    return PlyMaterial(
        e_l=v[0],
        e_t=v[1],
        g_lt=v[2],
        nu_l=v[3],
        nu_t=v[4],
        strength_l_tension=v[5],
        strength_l_compression=v[6],
        strength_t_tension=v[7],
        strength_t_compression=v[8],
        strength_shear=v[9],
        thickness=book.number(sheet, "H4"),
    )


def read_end_strength(book):
    """胴体太端強度の引数。"""
    n = lambda address: book.number(END_STRENGTH, address)  # noqa: E731
    return {
        "material": _strength_material(book, END_STRENGTH),
        "angles": list(book.block(END_STRENGTH, "U3:AB3")[0]),
        "outer": n("C3"),
        "inner": n("C7"),
        "bending": n("C25"),
        "safety": n("C40"),
        "counted": 7,  # 8層目の列は積層角だけで、剛性の式が入っていない
    }


def read_tee_strength(book):
    """上桁ねじり強度の引数。積層角は胴接積層構成シートから読む。"""
    n = lambda address: book.number(TEE_STRENGTH, address)  # noqa: E731
    _, angles, _ = read_laminate(book, JOINT_LAMINATE)
    return {
        "material": _strength_material(book, TEE_STRENGTH),
        "angles": angles,
        "outer": n("C3"),
        "inner": n("C7"),
        "torque": n("C27"),
        "safety": n("C40"),
    }


def read_calibration(book):
    n = lambda address: book.number(CALIBRATION, address)  # noqa: E731
    return {
        "thick_end": (n("C13"), n("C14")),
        "thin_end": (n("C15"), n("C16")),
        "length": n("C3"),
        "plies_all_round": n("C8"),
        "plies_band": n("C9"),
        "ply_thickness": n("F3"),
        "density": n("F4"),
        "measured_masses": [n(f"I{r}") + n(f"J{r}") for r in (5, 6, 7)],
    }


def _airfoil(book, x, z):
    first, last = 43, 43
    while book.text(COWL, f"{x}{last + 1}") is not None:
        last += 1
    return np.array(
        [[book.number(COWL, f"{c}{row}") for c in (x, z)] for row in range(first, last + 1)]
    )


def read_cowl(book):
    n = lambda address: book.number(COWL, address)  # noqa: E731
    return CowlSpec(
        side=_airfoil(book, "B", "C"),
        top=_airfoil(book, "D", "E"),
        chord=n("D4"),
        offset=(n("D5"), n("D6"), n("D7")),
        incidence=n("D8"),
        frame_count=int(n("D9")),
        divisions=int(n("D10")),
    )


def read_cowl_frame(book, number, points):
    """シートに出力されているフレームの座標。number は前縁側から0始まりの番号。"""
    first = 43 + number * (points + 2) + 1
    return book.block(COWL, f"G{first}:I{first + points - 1}")
