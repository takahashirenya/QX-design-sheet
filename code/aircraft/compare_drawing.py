"""型紙・マンドレル・図面用の出力を、Excelの保存値と比べる。"""

from pathlib import Path

import numpy as np

from aircraft import excel_drawing as xd
from aircraft.airfoil_shape import (
    airfoil_shape,
    fit_camber,
    fit_polars,
    load_polars,
)
from aircraft.checks import Check, cells, series
from aircraft.excel_io import LAMINATES
from aircraft.excel_structure import WING_AIRFOILS
from aircraft.mandrel import joint_outer_radius, mandrel_table
from aircraft.outline import three_view
from aircraft.prepreg import ply_widths

POLAR_FOLDER = Path(__file__).resolve().parents[2] / "Polar"


def compare_prepreg(book):
    names = ("根元の周長", "先の周長", "根元の幅", "先の幅")
    for sheet in LAMINATES:
        if not xd.has_prepreg_result(book, sheet):
            continue
        widths = ply_widths(**xd.read_prepreg(book, sheet))
        values = (
            widths.perimeter_root,
            widths.perimeter_tip,
            widths.width_root,
            widths.width_tip,
        )
        for name, value, row in zip(names, values, xd.read_prepreg_widths(book, sheet)):
            yield from series(f"{sheet} {name}", value, row)


def compare_mandrels(book):
    for sheet in xd.MANDREL_SHEETS:
        taper, ends = xd.read_mandrel(book, sheet)
        stations = ends.stations()
        values = np.vstack([stations, taper.radius(stations).T])
        expected = xd.read_mandrel_stations(book, sheet)
        yield from series(f"{sheet.name} 端の位置と太さ", values.ravel(), expected.ravel())
        for name, (length, tenon), rows in zip(
            ("NC熱線", "弓熱線"),
            xd.read_mandrel_lengths(book, sheet),
            xd.read_mandrel_tables(book, sheet),
        ):
            table = mandrel_table(taper, ends, length, sheet.count, tenon)
            values = np.column_stack([table.start, table.end, table.thick, table.thin])
            yield from series(f"{sheet.name} {name}", values.ravel(), rows.ravel())
    block = lambda name: book.block(sheet.name, xd.SECOND_SPAR_JOINT[name]).ravel()  # noqa: E731
    outer = joint_outer_radius(
        block("inner"), block("plies"), book.number(sheet.name, "D13")
    )
    yield from series("1番外径", outer, block("outer"))


def compare_airfoil_shapes(book):
    for sheet in xd.AIRFOIL_SHEETS:
        shape = airfoil_shape(
            xd.read_airfoil(book, sheet), *xd.read_plank_settings(book, sheet)
        )
        yield from cells(book, sheet, sheet, shape, xd.AIRFOIL_SHAPE_CELLS)
        count = len(shape.camber_z)
        expected = xd.read_camber_line(book, sheet, count)
        yield from series(f"{sheet} キャンバー", shape.camber_z, expected, scale=1.0)
        # 係数は桁落ちで動くので、近似した線の高さで比べる
        x = shape.camber_x[:, None] ** np.arange(9)
        values = x @ fit_camber(shape), x @ xd.read_camber_coefficients(book, sheet)
        yield from (
            Check(f"{sheet} 近似キャンバー[{i}]", a, b, absolute=1e-7)
            for i, (a, b) in enumerate(zip(*values))
        )


def compare_polars(book):
    # 尾翼の翼型は、保存されている係数がリポジトリの Polar とは別の解析結果から作られて
    # いるので、比べられない
    for sheet in WING_AIRFOILS:
        spec = xd.read_polar_range(book, sheet)
        polars = load_polars(
            POLAR_FOLDER / spec.foil, spec.foil, spec.reynolds, spec.alpha
        )
        fitted = fit_polars(polars)
        saved = xd.read_airfoil_polynomial(book, sheet)
        alpha = np.linspace(*spec.alpha, 26)
        for reynolds in spec.reynolds[:2]:
            values = zip(
                ("Cl", "Cd", "Cm"),
                fitted.evaluate(alpha, np.full(26, reynolds)),
                saved.evaluate(alpha, np.full(26, reynolds)),
            )
            for name, ours, theirs in values:
                # VBAの係数には、逆行列の桁落ちによる 1e-7 程度の誤差がある
                yield from (
                    Check(f"{sheet} {name} Re={reynolds:.0f} [{i}]", a, b, absolute=1e-6)
                    for i, (a, b) in enumerate(zip(ours, theirs))
                )


def compare_three_view(book):
    for name, points in three_view(**xd.read_three_view(book)).items():
        expected = xd.read_three_view_line(book, name, len(points))
        values = points[: len(expected)]
        yield from series(f"三面図 {name}", values.ravel(), expected.ravel(), scale=1.0)


COMPARISONS = {
    "マンドレル": compare_mandrels,
    "翼型の寸法": compare_airfoil_shapes,
    "断面係数の近似": compare_polars,
    "三面図": compare_three_view,
    "プリプレグの幅": compare_prepreg,
}
