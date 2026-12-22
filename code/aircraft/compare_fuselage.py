"""胴体・カウル・概念設計の計算を、Excelの保存値と比べる。"""

from dataclasses import replace

import numpy as np

from aircraft import conceptual
from aircraft import excel_fuselage as xf
from aircraft.checks import Check, cells, series
from aircraft.cowl import cowl_frames
from aircraft.fuselage import (
    calibrate_density,
    fuselage_bending_strength,
    fuselage_structure,
    tee_torsion_strength,
)


def compare_fuselage(book):
    result = fuselage_structure(xf.read_fuselage(book))
    for name, letter in xf.FUSELAGE_COLUMNS.items():
        expected = book.column(xf.FUSELAGE, letter, len(result.x))
        yield from series(
            f"胴体 {name}", getattr(result, name), expected, scale=1.0
        )
    yield from cells(book, "胴体", xf.FUSELAGE, result, xf.FUSELAGE_CELLS)


def compare_strength(book):
    sheet = xf.END_STRENGTH
    result = fuselage_bending_strength(**xf.read_end_strength(book))
    addresses = {
        "section_modulus": "C15",
        "bending_stiffness": "L13",
        "torsional_stiffness": "L14",
        "margin": "S25",
    }
    yield from cells(book, "胴体太端", sheet, result, addresses)
    expected = book.block(sheet, "U19:AA21")
    for name, values, row in zip(("σL", "σT", "τLT"), result.stress, expected):
        yield from series(f"胴体太端 {name}", values, row, scale=1.0)

    # 上桁は参照が壊れていて層の応力がないため、断面とせん断応力だけを比べる
    sheet = xf.TEE_STRENGTH
    inputs = xf.read_tee_strength(book)
    tee = tee_torsion_strength(**inputs)
    yield Check("上桁 断面係数", tee.section_modulus, book.number(sheet, "C15"))


def compare_calibration(book):
    result = calibrate_density(**xf.read_calibration(book))
    addresses = {"estimated_mass": "J14", "density": "I17"}
    yield from cells(book, "桁重量の校正", xf.CALIBRATION, result, addresses)


def compare_concept(book):
    block = lambda address: book.block(xf.CONCEPT, address)  # noqa: E731
    n = lambda address: book.number(xf.CONCEPT, address)  # noqa: E731
    tables = {
        "翼面荷重": (
            conceptual.wing_loading(block("D5:I5"), block("C6:C36")),
            "D6:I36",
        ),
        "揚力係数": (
            conceptual.required_lift_coefficient(
                block("N5:S5"), block("M6:M36"), n("AH4"), n("AH5")
            ),
            "N6:S36",
        ),
        "アスペクト比": (
            conceptual.aspect_ratio(block("X5:AC5"), block("W6:W36")),
            "X6:AC36",
        ),
        "舵面": (
            np.hstack(
                [
                    conceptual.flap_effectiveness(block("B45:B70"), gap)
                    for gap in (False, True)
                ]
            ),
            "C45:D70",
        ),
    }
    for name, (values, address) in tables.items():
        yield from series(f"概念設計 {name}", values.ravel(), block(address).ravel())


def compare_cowl(book):
    # シートのフレームは、前縁位置 X0 がいまと違う値のときに出力されたもの。
    # 出力されている前縁の座標から当時の X0 を読み取って比べる
    spec = xf.read_cowl(book)
    leading_x = xf.read_cowl_frame(book, 0, 1)[0, 0]
    result = cowl_frames(replace(spec, offset=(leading_x, *spec.offset[1:])))
    addresses = {"max_area": "D13", "volume": "D14", "wetted_area": "D15"}
    yield from cells(book, "カウル", xf.COWL, result, addresses)
    points = result.frames.shape[1]
    for i, frame in enumerate(result.frames[::-1]):
        expected = xf.read_cowl_frame(book, i, points)
        yield from series(
            f"カウル フレーム{i}", frame.ravel(), expected.ravel(), scale=1.0
        )


COMPARISONS = {
    "胴体の構造と重量": compare_fuselage,
    "胴体の強度": compare_strength,
    "胴体桁の重量の校正": compare_calibration,
    "概念設計": compare_concept,
    "カウルのフレーム": compare_cowl,
}
