"""シートの値から、三面図に描く形と文字をまとめる。"""

import math
from pathlib import Path

import numpy as np

from aircraft import drawing
from aircraft.outline import lifting_surface_sections
from aircraft.performance import wing_deflection
from design_sheets import model, pages
from design_sheets.layout import InputError

FIXED_FIGURES = Path("Templates") / "三面図_固定図.dxf"  # ブックのあるフォルダから
PEOPLE = (
    ("pilot", "パイロット"),
    ("leader", "設計責任者"),
    ("aerodynamics", "設計責任者（空力）"),
    ("structure", "設計責任者（構造）"),
    ("representative", "代表"),
)


def _along_to_y(position, fold):
    if fold is None or position <= fold[0]:
        return position
    return fold[0] + (position - fold[0]) * math.cos(math.radians(fold[1]))


def _wing(book, state):
    ribs = model.load_wing_ribs(book)
    sections = model.load_wing_sections(book)
    fold = next(((s.position, s.dihedral) for s in sections if s.dihedral), None)
    ribs_end = _along_to_y(model.load_ribs_end(book), fold)
    # 翼端材の途中の変わり目には寸法を入れない
    stations = [_along_to_y(s.position, fold) for s in sections]
    stations = [y for y in stations if y <= ribs_end + 1e-6] + [ribs.y[-1]]
    wing = drawing.WingShape(
        y=ribs.y,
        z=ribs.z,
        leading_edge=ribs.leading_edge,
        trailing_edge=ribs.trailing_edge,
        thickness=ribs.chord * ribs.thickness,
        half_rib=model.load_half_ribs(book, len(ribs.y)),
        plank=model.load_plank_end(book),
        stations=tuple(stations),
        fold=fold,
        ribs_end=ribs_end,
        deflected=wing_deflection(*model.load_wing(book, state), state),
    )
    return wing, ribs, sections


def _wing_sections(book, ribs, wing):
    """翼根・翼端材の付け根・翼端の断面 (点, xz) [m]。"""
    used = np.flatnonzero(ribs.mixture.any(axis=0))
    foils = model.foil_points(book, [model.WING_FOILS[i] for i in used])
    picks = [0, int(np.argmin(np.abs(ribs.y - wing.ribs_end))), len(ribs.y) - 1]
    spar = model.load_spar_position(book)
    sections = lifting_surface_sections(
        airfoils=np.tensordot(ribs.mixture[np.ix_(picks, used)], foils, axes=1),
        chord=ribs.chord[picks],
        spar_position=spar,
        thickness=ribs.thickness[picks],
        y=ribs.y[picks],
        z=ribs.z[picks],
        incidence=ribs.incidence[picks],
    )
    return [points[:, [0, 2]] for points in sections]


def _surface(book, load, foil, arm, height, control=()):
    _, ribs = load(book)
    return drawing.TailShape(
        position=ribs.station,
        leading_edge=ribs.leading_edge,
        trailing_edge=ribs.trailing_edge,
        arm=arm,
        height=height,
        foil=model.foil_points(book, [foil])[0],
        control=control,
    )


def _body(fuselage, main_start):
    order = np.argsort(fuselage.x, kind="stable")
    return drawing.Body(
        x=fuselage.x[order],
        half_width=np.abs(fuselage.y[order]),
        z=fuselage.z[order],
        radius_z=1.0e-3 * fuselage.outer_major[order],
        radius_y=1.0e-3 * fuselage.outer_minor[order],
        main_start=main_start,
    )


def _cowl(result):
    frames = result.frames[np.argsort(result.frames[:, 0, 0])]
    widest = np.argmax(np.ptp(frames[:, :, 2], axis=1))
    return drawing.CowlShape(
        x=frames[:, 0, 0],
        half_width=frames[:, :, 1].max(axis=1),
        upper=frames[:, :, 2].max(axis=1),
        lower=frames[:, :, 2].min(axis=1),
        section=frames[widest][:, 1:],
    )


def _area(position, chord):
    return float(np.trapezoid(chord, position))


def _foil_name(book, sheet):
    return model.sheet_airfoil_name(book, sheet).rsplit(".", 1)[0]


def _labels(book, aircraft, ribs, sections, config, state, tail_incidence):
    titles = pages.DRAWING.read(book, "titles")
    parts = pages.DRAWING.read(book, "parts")
    y = np.concatenate([[0.0], np.cumsum(np.diff(ribs.y))])
    area = 2.0 * _area(y, ribs.chord)
    mac = 2.0 * _area(y, ribs.chord**2) / area
    span = 2.0 * ribs.y[-1]
    tail, fin = aircraft.tail, aircraft.fin
    tail_area = 2.0 * _area(tail.position, tail.leading_edge - tail.trailing_edge)
    fin_area = _area(fin.position, fin.leading_edge - fin.trailing_edge)
    mass = config.airframe_mass + config.pilot_mass
    nose, end = drawing.overall_length(aircraft)
    # ねじり下げは、翼端材を除いた主翼の両端で比べる
    limit = model.load_ribs_end(book) + 1e-6
    root, outer = sections[0], [s for s in sections if s.position <= limit][-1]
    specs = (
        (
            ("全幅", f"{span:.1f}m"),
            ("全長", f"{end - nose:.2f}m"),
            ("主翼面積", f"{area:.2f}m²"),
            ("アスペクト比", f"{span**2 / area:.2f}"),
            ("平均空力翼弦長", f"{mac:.3f}m"),
            ("機体重量", f"{config.airframe_mass:.2f}kg"),
            ("総重量", f"{mass:.2f}kg"),
            ("翼面荷重", f"{mass / area:.2f}kgf/m²"),
            ("全備重心位置", f"{100.0 * config.cg_position:.1f}%MAC"),
            ("主翼桁位置", f"{100.0 * model.load_spar_position(book):.1f}%MAC"),
            ("主翼翼型", titles["wing_foil"]),
        ),
        (
            ("水平尾翼面積", f"{tail_area:.2f}m²"),
            ("水平尾翼容積比", f"{tail_area * tail.arm / (area * mac):.3f}"),
            ("垂直尾翼面積", f"{fin_area:.3f}m²"),
            ("垂直尾翼容積比", f"{fin_area * fin.arm / (area * span):.5f}"),
            ("水平尾翼翼型", _foil_name(book, model.TAIL_FOIL)),
            ("垂直尾翼翼型", _foil_name(book, model.FIN_FOIL)),
            ("構造強度", titles["load"]),
            ("巡航速度", f"{state.airspeed:.2f}m/s"),
            ("翼根取付角", f"{root.incidence:.3f}°"),
            ("ねじり下げ", f"{root.incidence - outer.incidence:.3f}°"),
            ("水平尾翼取付角", f"{tail_incidence:.1f}°"),
        ),
    )
    foils = tuple(
        (title, _foil_name(book, section.foil), model.foil_points(book, [section.foil])[0])
        for title, section in (("翼根側", root), ("翼端側", sections[-1]))
    )
    return drawing.Labels(
        name=titles["name"],
        team=titles["team"] or "",
        people=tuple((role, titles[key]) for key, role in PEOPLE if titles[key]),
        specs=specs,
        control=titles["control"],
        foils=foils,
        parts=tuple(zip(parts["number"], parts["name"], parts["material"])),
    )


def three_view_data(book, load_fuselage, load_cowl):
    """(Aircraft, Labels, 尺度, 確かめてほしいことの説明)。

    胴体とカウルは、シートの入力が足りなければ省く。
    """
    state = model.load_state(book)
    config, tail_incidence = model.load_config(book)
    shape = pages.DRAWING.read(book, "shape")
    scale = shape.pop("scale")
    if scale <= 0.0:
        raise InputError("三面図の尺度は0より大きくしてください")
    wing, ribs, sections = _wing(book, state)
    root, end, tip = _wing_sections(book, ribs, wing)
    rudder = pages.TAIL.read(book, "rudder")
    notes, found = [], {}
    for key, name, load in (("body", "胴体", load_fuselage), ("cowl", "カウル", load_cowl)):
        try:
            found[key] = load(book)
        except InputError as error:
            notes.append(f"{name}は描いていません（{error}）")
    if "body" in found:
        start = pages.FUSELAGE.read(book, "points")["x"][2]
        found["body"] = _body(found["body"], start)
    if "cowl" in found:
        found["cowl"] = _cowl(found["cowl"])
        if found["cowl"].x[0] >= 0.0:
            notes.append(
                "カウルの前縁が主翼の桁より後ろにあります。カウルの X0 は、桁より前なら負の値にしてください"
            )
    aircraft = drawing.Aircraft(
        wing=wing,
        spars=tuple(drawing.SparTube(*spar) for spar in model.load_spars(book)),
        tail=_surface(
            book,
            model.load_tail,
            model.TAIL_FOIL,
            config.tail_arm,
            pages.EXPORT.read(book, "settings")["tail_height"],
        ),
        fin=_surface(
            book,
            model.load_fin,
            model.FIN_FOIL,
            config.fin_arm,
            config.fin_bottom_height,
            (rudder["root_ratio"], rudder["tip_ratio"]),
        ),
        details=drawing.Details(**shape),
        root_section=root,
        end_section=end,
        tip_section=tip,
        **found,
    )
    labels = _labels(book, aircraft, ribs, sections, config, state, tail_incidence)
    return aircraft, labels, scale, notes
