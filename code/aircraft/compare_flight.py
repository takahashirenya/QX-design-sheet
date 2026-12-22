"""シミュレータ用の出力を、Excelの保存値と比べる。"""

import numpy as np

from aircraft import excel_flight as xt
from aircraft import excel_io as xl
from aircraft.checks import Check, cells, series
from aircraft.flight_model import DEGREES, ForcePolynomial, plane_rows, simulator_parameters
from aircraft.whole_aircraft import cg_shift_derivatives, evaluate


def _inputs(book):
    wing = xl.read_surface_summary(book, xl.WING)
    tail = xl.read_surface_summary(book, xl.TAIL)
    config, state = xl.read_aircraft_config(book), xl.read_state(book)
    aircraft = evaluate(
        wing=wing,
        wing_lateral=xl.read_lateral_derivatives(book, xl.WING),
        tail=tail,
        fin=xl.read_surface_summary(book, xl.FIN),
        fin_lateral=xl.read_lateral_derivatives(book, xl.FIN),
        config=config,
        state=state,
    )
    return aircraft, wing, tail, config, state


def compare_cg_shift(book):
    aircraft, wing, tail, config, state = _inputs(book)
    result = cg_shift_derivatives(aircraft, wing, tail, config, state)
    yield from cells(book, "重心移動", xl.AIRCRAFT, result, xt.CG_SHIFT_CELLS)


def compare_plane_file(book):
    """PLANE.txt の表。力の多項式は古い設計で計算された値なので比べない。"""
    aircraft, wing, tail, config, state = _inputs(book)
    shift = cg_shift_derivatives(aircraft, wing, tail, config, state)
    terms = (DEGREES[0] + 1) * (DEGREES[1] + 1) * (DEGREES[2] + 1)
    empty = ForcePolynomial(np.zeros((3, terms)))
    rows = plane_rows(empty, aircraft, wing, config, state, shift.cm)
    expected = np.vstack(xt.read_plane_rows(book))
    for i, (row, reference) in enumerate(zip(rows[:5] + rows[8:], expected)):
        yield from series(f"PLANE.txt {i}行目", row, reference[: len(row)])


def compare_simulator(book):
    aircraft, wing, tail, config, state = _inputs(book)
    parameters = simulator_parameters(
        aircraft=aircraft,
        wing=wing,
        tail=tail,
        config=config,
        state=state,
        **xt.read_simulator_inputs(book),
    )
    for (name, value), (label, expected) in zip(
        parameters, xt.read_simulator_sheet(book), strict=True
    ):
        if name != label:
            raise ValueError(f"シム用シートの並びが違います: {name} と {label}")
        yield Check(f"シム用 {name}", value, expected)


COMPARISONS = {
    "重心移動の微係数": compare_cg_shift,
    "NLFSの入力ファイル": compare_plane_file,
    "シム用シート": compare_simulator,
}
