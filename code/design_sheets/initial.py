"""計算シートの初期値を、移植元のブックから読む。

セル番地は aircraft フォルダの excel_ で始まるファイルにまとめてあり、ここでは
読み取った値を計算シートの項目に振り分けるだけにする。
"""

from dataclasses import asdict

import numpy as np

from aircraft import excel_drawing as xd
from aircraft import excel_flight as xt
from aircraft import excel_fuselage as xf
from aircraft import excel_io as xl
from aircraft import excel_structure as xs
from design_sheets import pages

LAMINATE_NAMES = dict(
    zip(
        xl.LAMINATES,
        ("0番", "1番", "2番", "3番", "4番", "水平尾翼", "垂直尾翼", "胴接", "胴体"),
    )
)
JOINTS = ("0番桁", "横桁の後端（T字）", "胴体太端", "胴接細端", "胴体細端")
TUBES = (("横桁", "胴接"), ("上桁", "胴接"), ("胴接", "胴接"), ("胴体桁", "胴体"))


def _records(**columns):
    return [dict(zip(columns, row)) for row in zip(*columns.values())]


def _aircraft(book):
    config = asdict(xl.read_aircraft_config(book))
    config["tail_incidence"] = xl.read_tail_incidence(book)
    values = {k: config for k in ("mass", "others", "tail", "body")}
    values["state"] = asdict(xl.read_state(book))
    return values


def _analysis(book):
    inputs = xt.read_simulator_inputs(book)
    x, y, _ = inputs["cg"]
    return {
        "simulator": {
            "name": "QX-26",
            "cg_x": x,
            "cg_y": y,
            "pilot_neutral": inputs["pilot_neutral"],
        },
        "settings": {
            "control": "重心移動" if xl.read_control_method(book) else "エレベータ"
        },
    }


def _surface(book, sheet):
    geometry = asdict(xl.read_surface_geometry(book, sheet))
    geometry["spacing"] = geometry["dy"]
    table = xs.read_section_table(book, sheet)
    # 長さ0の区間は、平面形を変えない
    keep = np.append(True, np.diff(table.position) > 0.0)
    sections = _records(position=table.position[keep], chord=table.chord[keep])
    return geometry, sections


def _tail(book):
    tail, tail_sections = _surface(book, xl.TAIL)
    fin, fin_sections = _surface(book, xl.FIN)
    _, root, tip, naca, skin = xl.read_control_surface(book)
    return {
        "tail": tail,
        "tail_sections": tail_sections,
        "fin": fin,
        "fin_sections": fin_sections,
        "rudder": {"root_ratio": root, "tip_ratio": tip, "naca": naca, "skin": skin},
    }


def _mass(book):
    parts = xs.read_aircraft_parts(book)
    return {
        "parts": [
            {"name": name, **asdict(part)}
            for name, part in zip(xs.AIRCRAFT_PARTS, parts)
        ]
    }


def _laminate(book):
    materials, plies = [], []
    for sheet, name in LAMINATE_NAMES.items():
        material, angles, digits = xl.read_laminate(book, sheet)
        row = {"name": name, "digits": digits, **asdict(material)}
        row["thickness"] *= 1.0e3
        materials.append(row)
        plies.append(
            {"name": name, **{f"ply{i}": a for i, a in enumerate(angles, start=1)}}
        )
    return {"material": materials, "plies": plies}


def _fuselage(book):
    spec = xf.read_fuselage(book)
    layout = spec.layout
    tubes = []
    for (name, laminate), tube in zip(
        TUBES, (spec.pipe, spec.tee, spec.joint, spec.body)
    ):
        tubes.append({"name": name, "laminate": laminate, **asdict(tube)})
    calibration = xf.read_calibration(book)
    thick, thin = calibration["thick_end"], calibration["thin_end"]
    masses = calibration["measured_masses"]
    return {
        "points": _records(name=JOINTS, x=layout.x, y=layout.y, z=layout.z),
        "tubes": tubes,
        "settings": asdict(spec),
        "end": xf.read_end_strength(book),
        "tee": xf.read_tee_strength(book),
        "calibration": {
            **calibration,
            "thick_vertical": thick[0],
            "thick_horizontal": thick[1],
            "thin_vertical": thin[0],
            "thin_horizontal": thin[1],
            "measured_mass": sum(masses) / len(masses),
        },
    }


def _cowl(book):
    """翼型はブックに座標だけがあり名前がないので、空欄のままにする。"""
    spec = xf.read_cowl(book)
    x, y, z = spec.offset
    return {"input": {**asdict(spec), "side": None, "top": None, "x": x, "y": y, "z": z}}


def _mandrel(book):
    sheet = xd.MANDREL_SHEETS[0]
    taper, ends = xd.read_mandrel(book, sheet)
    (r1, r2), (x1, x2) = taper.radii, taper.positions
    hot_wire, bow = xd.read_mandrel_lengths(book, sheet)
    return {
        "taper": {
            "x1": x1,
            "vertical1": r1[0],
            "horizontal1": r1[1],
            "x2": x2,
            "vertical2": r2[0],
            "horizontal2": r2[1],
        },
        "ends": {
            "thick": ends.finished[0],
            "thin": ends.finished[1],
            "trim_thick": ends.trim[0],
            "trim_thin": ends.trim[1],
            "margin_thick": ends.margin[0],
            "margin_thin": ends.margin[1],
        },
        "hot_wire": dict(zip(("length", "tenon"), hot_wire)),
        "bow": dict(zip(("length", "tenon"), bow)),
    }


def _prepreg(book):
    """型紙の計算結果が残っている最初の桁。"""
    sheet = next(s for s in xl.LAMINATES if xd.has_prepreg_result(book, s))
    values = xd.read_prepreg(book, sheet)
    mandrel, settings = values["mandrel"], values["settings"]
    return {
        "input": {
            "spar": LAMINATE_NAMES[sheet],
            "length": mandrel.length,
            "root_minor": mandrel.root[0],
            "root_major": mandrel.root[1],
            "tip_minor": mandrel.tip[0],
            "tip_major": mandrel.tip[1],
            "thickness": values["thickness"],
            **asdict(settings),
        },
        "plies": [
            {**asdict(ply), "kind": "オビ" if ply.band else "全周"}
            for ply in values["plies"]
        ],
    }


def _export(book):
    return {"settings": {"tail_height": xd.read_tail_height(book)}}


def read_initial(book):
    """移植元のブック（aircraft.excel_io.Workbook）から {シート名: 初期値} を作る。"""
    readers = {
        pages.AIRCRAFT: _aircraft,
        pages.ANALYSIS: _analysis,
        pages.TAIL: _tail,
        pages.MASS: _mass,
        pages.LAMINATE: _laminate,
        pages.FUSELAGE: _fuselage,
        pages.COWL: _cowl,
        pages.MANDREL: _mandrel,
        pages.PREPREG: _prepreg,
        pages.EXPORT: _export,
    }
    return {page.name: read(book) for page, read in readers.items()}
