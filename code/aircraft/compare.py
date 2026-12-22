"""Excelに保存されている計算結果と、移植したPythonの結果を並べて比べる。

使い方（codeフォルダで実行）: python -m aircraft.compare <ブックのパス>
"""

import argparse
from dataclasses import dataclass

from aircraft import excel_io as xl
from aircraft.control_surface import dbox_section, linear_control_ratios
from aircraft.laminate import compressive_strength, laminate_stiffness
from aircraft.tail_surface import solve_horizontal_tail, solve_vertical_tail
from aircraft.tube_section import ellipse_tube
from aircraft.whole_aircraft import cowl_drag_coefficient, evaluate


@dataclass(frozen=True)
class Check:
    """1項目の比較。許容差は、相対誤差と絶対誤差のどちらかに入ればよい。"""

    name: str
    value: float
    expected: float
    relative: float = 1e-9
    absolute: float = 0.0

    @property
    def ok(self):
        limit = max(self.relative * abs(self.expected), self.absolute)
        return abs(self.value - self.expected) <= limit


def run_horizontal_tail(book):
    return solve_horizontal_tail(
        xl.read_surface_geometry(book, xl.TAIL),
        xl.read_state(book, xl.TAIL),
        incidence=xl.read_tail_incidence(book),
        downwash_angle=xl.read_tail_downwash(book),
        tail_arm=xl.read_aircraft_config(book).tail_arm,
        wing_mac=xl.read_surface_summary(book, xl.WING).mac,
    )


def run_vertical_tail(book, fin_bottom=None):
    config = xl.read_aircraft_config(book)
    wing = xl.read_surface_summary(book, xl.WING)
    return solve_vertical_tail(
        xl.read_surface_geometry(book, xl.FIN),
        xl.read_state(book, xl.FIN),
        fin_arm=config.fin_arm,
        fin_bottom=config.fin_bottom if fin_bottom is None else fin_bottom,
        wing_area=wing.area,
        wing_span=wing.span,
    )


def run_aircraft(book):
    return evaluate(
        wing=xl.read_surface_summary(book, xl.WING),
        wing_lateral=xl.read_lateral_derivatives(book, xl.WING),
        tail=xl.read_surface_summary(book, xl.TAIL),
        fin=xl.read_surface_summary(book, xl.FIN),
        fin_lateral=xl.read_lateral_derivatives(book, xl.FIN),
        config=xl.read_aircraft_config(book),
        state=xl.read_state(book),
    )


def compare_wing(book):
    # xlwings を読み込むのは主翼の計算だけなので、ここで import する
    from LLT import vlm_wing

    wing, state, data = xl.read_wing(book)
    result = vlm_wing(wing, state, data, output_circulation_position=True)
    # VBAは右翼端の角度だけ [deg] への変換が抜けており、翼端の形がわずかに違う。
    # Pythonは正しく変換しているので、その差の分だけ許容差を広げる（翼端の上反角が
    # 効く横・方向の微係数で最大0.45%、ほかは0.04%以下）。
    for name, cell in xl.WING_CELLS.items():
        value = float(result["Specifications"][name])
        yield Check(f"主翼 {name}", value, book.number(xl.WING, cell), relative=5e-3)


def compare_tail(book):
    result = run_horizontal_tail(book)
    n = len(result.circulation) // 2
    yield from _cells(book, "水平尾翼", xl.TAIL, result, xl.SURFACE_CELLS)
    for name, letter in xl.STRIP_COLUMNS.items():
        expected = book.column(xl.TAIL, letter, n)
        yield from _series(f"水平尾翼 {name}", getattr(result, name)[n:], expected)


def compare_fin(book):
    # 保存値の一部は、重心高さがいまの値に変わる前に計算されている。
    # そのときの下端高さを使わないと、高さが関わる値は比べられない。
    result, derivatives = run_vertical_tail(book, xl.read_calculated_fin_bottom(book))
    n = len(result.circulation)
    # 保存されている条件は横滑り0で、揚力は翼型のごく小さい反りの分しかない。
    # 桁落ちが残るので、揚力に関わる値の許容差を広げる。
    loose = 1e-5
    yield from _cells(book, "垂直尾翼", xl.FIN, result, xl.SURFACE_CELLS, loose)
    yield from _cells(book, "垂直尾翼", xl.FIN, derivatives, xl.LATERAL_CELLS)
    for name, letter in xl.STRIP_COLUMNS.items():
        # シートには上端側から順に書かれている
        expected = book.column(xl.FIN, letter, n)
        values = getattr(result, name)[::-1]
        yield from _series(f"垂直尾翼 {name}", values, expected, loose)


def compare_sections(book):
    dimensions, divisions = xl.read_spar_dimensions(book)
    cache = {}
    for size in map(tuple, dimensions.tolist()):
        if size not in cache:
            cache[size] = ellipse_tube(*size, divisions=divisions)
    results = [cache[size] for size in map(tuple, dimensions.tolist())]
    for name, letter in xl.SECTION_COLUMNS.items():
        expected = book.column(xl.SPAR, letter, len(results))
        yield from _series(f"桁断面 {name}", [getattr(r, name) for r in results], expected)


def compare_laminates(book):
    for sheet in xl.LAMINATES:
        material, angles, digits = xl.read_laminate(book, sheet)
        result = laminate_stiffness(material, angles)
        for name, cells in xl.LAMINATE_CELLS.items():
            value = getattr(result, name)
            values = value if isinstance(value, tuple) else (value,)
            expected = [book.number(sheet, cell) for cell in cells]
            # 対称積層で0になるはずの項は丸め誤差だけが残るので、同じ組の最大値を基準にする
            # （カップリング係数は組ごと0なので、面内剛性×板厚を基準にする）
            scale = max(map(abs, expected))
            if name == "b":
                scale = result.a[0] * result.thickness
            checks = _series(f"{sheet.strip()} {name}", values, expected, scale=scale)
            yield from checks
        yield Check(
            f"{sheet.strip()} 最大合応力",
            compressive_strength(material, angles, digits),
            book.number(sheet, xl.LAMINATE_STRENGTH_CELL),
        )


def compare_control_surface(book):
    chord, root, tip, naca, skin = xl.read_control_surface(book)
    ratios = linear_control_ratios(root, tip, len(chord) - 1)
    results = [dbox_section(c, r, naca, skin) for c, r in zip(chord, ratios)]
    for name, letter in xl.DBOX_COLUMNS.items():
        expected = book.column(xl.FIN, letter, len(results))
        yield from _series(f"D-BOX {name}", [getattr(r, name) for r in results], expected)


def compare_aircraft(book):
    result = run_aircraft(book)
    yield from _cells(book, "全機", xl.AIRCRAFT, result, xl.AIRCRAFT_CELLS)
    state, config = xl.read_state(book), xl.read_aircraft_config(book)
    yield Check(
        "全機 カウル抗力係数（VBA）",
        cowl_drag_coefficient(
            xl.read_cowl_polynomial(book),
            config.cowl_cd,
            state.alpha,
            state.airspeed,
            config.cowl_length,
            state.density,
        ),
        book.number(xl.AIRCRAFT, xl.COWL_CD_CELL),
    )


COMPARISONS = {
    "主翼": compare_wing,
    "水平尾翼": compare_tail,
    "垂直尾翼": compare_fin,
    "桁断面": compare_sections,
    "積層板": compare_laminates,
    "D-BOX": compare_control_surface,
    "全機計算": compare_aircraft,
}


def _cells(book, label, sheet, result, cells, relative=1e-9):
    for name, cell in cells.items():
        expected = book.number(sheet, cell)
        yield Check(f"{label} {name}", getattr(result, name), expected, relative)


def _series(label, values, expected, relative=1e-9, scale=0.0):
    if len(values) != len(expected):
        raise ValueError(f"{label}: 要素数が違います（{len(values)} と {len(expected)}）")
    for i, (value, reference) in enumerate(zip(values, expected)):
        yield Check(
            f"{label}[{i}]", float(value), float(reference), relative, scale * 1e-12
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workbook", help="比較するExcelブック（.xlsm）のパス")
    args = parser.parse_args()

    book = xl.Workbook(args.workbook)
    for title, compare in COMPARISONS.items():
        checks = list(compare(book))
        bad = [c for c in checks if not c.ok]
        print(f"{title}: {len(checks)}項目中 {len(checks) - len(bad)}項目が一致")
        for c in bad[:20]:
            print(f"  {c.name}: Python {c.value:.10g} / Excel {c.expected:.10g}")
        if len(bad) > 20:
            print(f"  ほか {len(bad) - 20}項目")


if __name__ == "__main__":
    main()
