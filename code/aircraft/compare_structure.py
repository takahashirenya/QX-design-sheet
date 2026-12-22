"""平面形・桁・重量の計算を、Excelの保存値と比べる。"""

import math

from aircraft import excel_io as xl
from aircraft import excel_structure as xs
from aircraft.checks import Check, cells, series
from aircraft.control_surface import dbox_section, linear_control_ratios
from aircraft.planform import summarize
from aircraft.spar import deflect, spar_stress, spar_table
from aircraft.weight import (
    MassProperties,
    combine,
    fin_mass_properties,
    rudder_fin_weight,
    secondary_weight,
    section_numbers,
    tube_weight,
    wing_mass_properties,
    wing_weights,
)


ONE_SIDED = (xl.FIN, xs.FIN_WITH_SPAR)


def compare_planform(book):
    for sheet in (xl.WING, xl.TAIL, xl.FIN, xs.FIN_WITH_SPAR):
        label = f"平面形 {sheet}"
        table = xs.read_section_table(book, sheet)
        summary = summarize(table, both_sides=sheet not in ONE_SIDED)
        yield from cells(book, label, sheet, summary, xs.PLANFORM_CELLS)
        yield Check(
            f"{label} area_centroid",
            summary.area_centroid,
            book.number(sheet, xs.PLANFORM_CENTROID),
        )
        ribs = xs.read_rib_geometry(book, sheet)
        for name, letter in xs.RIB_COLUMNS.items():
            if sheet in ONE_SIDED and name == "elliptic_chord":
                continue  # 垂直尾翼のシートには無い
            # 楕円翼のコード長は、翼端で平方根の中が負になりエラー値になる
            count = len(ribs.station) - (name == "elliptic_chord")
            expected = book.column(sheet, letter, count)
            values = getattr(ribs, name)[:count]
            yield from series(f"{label} {name}", values, expected, scale=1.0)


def wing_spars(book):
    tubes, joints, density = xs.read_spar_tubes(book)
    ribs = xs.read_rib_geometry(book, xl.WING)
    tip = ribs.station[-1] + ribs.station_width[-1]
    # 移植元の原本では、3番桁のヤング率の参照がずれている。直したブックでは積層構成の値になる
    outermost = book.column(xl.SPAR, xs.SPAR_COLUMNS["young_modulus"], len(ribs.station))[-2]
    misreferenced = not math.isclose(outermost, tubes[3].young_modulus, rel_tol=1e-9)
    table = spar_table(tubes, joints, ribs.station, tip, density, misreferenced)
    return ribs, joints, table


def compare_spar(book):
    ribs, _, table = wing_spars(book)
    count = len(ribs.station)
    for name, letter in xs.SPAR_COLUMNS.items():
        expected = book.column(xl.SPAR, letter, count)
        yield from series(f"桁 {name}", getattr(table, name), expected)
    for k, cell in enumerate(xs.SPAR_WEIGHT_CELLS):
        expected = book.number(xl.SPAR, cell)
        yield Check(f"桁 {k}番の重量", table.tube_weight(k), expected)
    stress = spar_stress(table, *xs.read_bending(book, count))
    for name, letter in xs.STRESS_COLUMNS.items():
        expected = book.column(xl.SPAR, letter, count - 1)
        yield from series(f"桁 {name}", getattr(stress, name)[:-1], expected)


def compare_deflection(book):
    given = xs.read_deflection_input(book)
    result = deflect(**vars(given))
    for name, letter in xs.DEFLECTION_COLUMNS.items():
        expected = book.column(xl.DEFLECTION, letter, len(given.load))
        yield from series(f"たわみ {name}", getattr(result, name), expected)


def compare_wing_weight(book):
    ribs, joints, spars = wing_spars(book)
    count = len(ribs.station)
    spacing = float(ribs.station[2] - ribs.station[1])
    section = section_numbers(count, spacing, joints.start)
    spec, airfoils, extras = xs.read_wing_secondary(book, section)
    weights = wing_weights(
        section, spars, secondary_weight(ribs, spec, airfoils), extras
    )
    yield from cells(book, "主翼の重量", xl.WING, weights, xs.WING_WEIGHT_CELLS)
    expected = book.column(xl.WING, xs.WING_RIB_WEIGHT_COLUMN, count)
    yield from series("主翼 リブごとの重量", weights.per_rib, expected)
    properties = wing_mass_properties(
        weights.per_rib, *xs.read_wing_shape(book, count), weights.listed_total
    )
    yield from _mass(book, "主翼", properties)


def _mass(book, part, properties):
    expected = xs.read_mass_properties(book, part)
    for name in MassProperties.__dataclass_fields__:
        value = getattr(properties, name)
        yield Check(f"{part} {name}", value, getattr(expected, name), absolute=1e-12)


def compare_tail_weight(book):
    ribs = xs.read_rib_geometry(book, xl.TAIL)
    result = secondary_weight(ribs, *xs.read_tail_secondary(book))
    for name, letter in xs.SECONDARY_COLUMNS.items():
        expected = book.column(xl.TAIL, letter, len(ribs.station))
        values = getattr(result, name) + 0.0 * ribs.station
        yield from series(f"水平尾翼 {name}の重量", values, expected, scale=1.0)
    spar = tube_weight(**vars(xs.read_tail_spar(book)))
    yield Check("水平尾翼 桁の重量", spar, book.number(xl.TAIL, xs.TAIL_SPAR_CELL))
    other = book.number(xl.TAIL, xs.TAIL_OTHER_CELL)
    mass = spar + 2.0 * float(result.total.sum()) + other
    yield Check("水平尾翼 重量", mass, book.number(xl.TAIL, xs.TAIL_TOTAL_CELL))
    # シートでは桁の重量を、片側のリブ区間の数で割って両側に配る（両翼で2倍になる）
    bays = len(ribs.station) - 1
    per_rib = result.total + spar / bays * 2.0
    height = xs.read_fin_bottom_height(book)
    height += summarize(xs.read_section_table(book, xl.FIN), False).span
    config = xl.read_aircraft_config(book)
    properties = wing_mass_properties(
        per_rib, ribs.y, ribs.z, mass, x=config.tail_arm, height=height, about=0.0
    )
    yield from _mass(book, "水平尾翼", properties)


def compare_fin_weight(book):
    ribs = xs.read_rib_geometry(book, xl.FIN)
    chord, root, tip, naca, skin = xl.read_control_surface(book)
    ratios = linear_control_ratios(root, tip, len(chord) - 1)
    sections = [dbox_section(c, r, naca, skin) for c, r in zip(chord, ratios)]
    spacing = float(ribs.station[1])
    result = rudder_fin_weight(ribs, sections, spacing, xs.read_rudder_fin_spec(book))
    for name, cell in xs.FIN_WEIGHT_CELLS.items():
        value = float(getattr(result, name).sum())
        yield Check(f"垂直尾翼 {name}の重量", value, book.number(xl.FIN, cell))
    area = book.number(xl.FIN, xs.FIN_RUDDER_AREA_CELL)
    yield Check("垂直尾翼 舵面積", result.rudder_area, area)
    mass = float(result.per_rib.sum())
    mass += sum(book.number(xl.FIN, cell) for cell in xs.FIN_EXTRA_CELLS)
    yield Check("垂直尾翼 重量", mass, book.number(xl.FIN, xs.FIN_TOTAL_CELL))
    properties = fin_mass_properties(
        result.per_rib,
        ribs.y,
        mass,
        x=xl.read_aircraft_config(book).fin_arm,
        bottom=xs.read_fin_bottom_height(book),
    )
    yield from _mass(book, "垂直尾翼", properties)


def compare_mass(book):
    total = combine(xs.read_aircraft_parts(book))
    for name, cell in xs.AIRCRAFT_MASS_CELLS.items():
        value, expected = getattr(total, name), book.number(xs.WEIGHT, cell)
        yield Check(f"全機 {name}", value, expected, absolute=1e-12)
    lines = xs.read_weight_lines(book)
    sums = (sum(x.estimated for x in lines), sum(x.used for x in lines))
    for label, value, cell in zip(("推算", "採用値"), sums, xs.WEIGHT_TOTAL_CELLS):
        yield Check(f"機体重量 {label}", value, book.number(xs.WEIGHT, cell))


COMPARISONS = {
    "平面形": compare_planform,
    "桁": compare_spar,
    "たわみ・ねじり": compare_deflection,
    "主翼の重量": compare_wing_weight,
    "水平尾翼の重量": compare_tail_weight,
    "垂直尾翼の重量": compare_fin_weight,
    "機体の重量と慣性モーメント": compare_mass,
}
