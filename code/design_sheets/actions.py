"""計算シートのボタンから呼ぶ関数。引数なしで、呼び出し元のブックを読み書きする。

VBAからは RunPythonScript "design_sheets.actions", "<関数名>" の形で呼び出す。
"""

import functools
import math
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path

import numpy as np
import xlwings as xw

from aircraft.control_surface import dbox_section, linear_control_ratios
from aircraft.cowl import CowlSpec, cowl_frames, write_fusion_frames
from aircraft.drawing import draw_three_view, save_pdf
from aircraft.flight_model import (
    fit_forces,
    plane_rows,
    plane_text,
    sample_forces,
    simulator_parameters,
)
from aircraft.fuselage import (
    FuselageLayout,
    FuselageSpec,
    FuselageTube,
    calibrate_density,
    fuselage_bending_strength,
    fuselage_structure,
    tee_torsion_strength,
)
from aircraft.laminate import compressive_strength, laminate_stiffness
from aircraft.mandrel import MandrelTaper, SparEnds, mandrel_table, write_mandrel_csv
from aircraft.outline import (
    XflrSection,
    fin_sections,
    lifting_surface_sections,
    write_sections,
    xflr5_wing,
)
from aircraft.performance import (
    angle_range,
    best_glide,
    ground_effect,
    path_angle_in_wind,
    solve_wing,
    sweep_fin_beta,
    sweep_plane_alpha,
    sweep_tail_alpha,
    sweep_wing_beta,
    trim_polar,
    trim_polar_by_height,
)
from aircraft.prepreg import (
    CutSettings,
    PlyLayout,
    SparMandrel,
    cut_lines,
    ply_widths,
    write_cut_sheets,
)
from aircraft.tail_surface import solve_horizontal_tail, solve_vertical_tail
from aircraft.whole_aircraft import cg_shift_derivatives, evaluate
from design_sheets import model, pages
from design_sheets.drawing_data import FIXED_FIGURES, three_view_data
from design_sheets.layout import InputError

OUTPUT_FOLDER = "設計シート"  # Outputs の下に作る


def button(function):
    """ブックを渡して実行し、戻り値の文と、入力の誤りを画面に出す。"""

    @functools.wraps(function)
    def run():
        book = xw.Book.caller()
        try:
            message = function(book)
        except InputError as error:
            book.app.alert(str(error), title="設計シート", mode="critical")
            return
        if message:
            book.app.alert(message, title="設計シート", mode="info")

    return run


def _output_folder(book, kind):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(book.fullname).parent / "Outputs" / OUTPUT_FOLDER
    folder = root / f"{kind}_{stamp}"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


# ---------------------------------------------------------------- 全機計算・尾翼


def _solve_surfaces(book, state):
    """主翼・水平尾翼・垂直尾翼を計算する。"""
    config, incidence = model.load_config(book)
    solved = solve_wing(*model.load_wing(book, state), state)
    wing, lateral = model.wing_summary(solved)
    downwash = 2.0 * solved["epsilon"] if config.tail_type == "Conventional" else 0.0
    tail = solve_horizontal_tail(
        model.load_tail(book)[0], state, incidence, downwash, config.tail_arm, wing.mac
    )
    fin, fin_lateral = solve_vertical_tail(
        model.load_fin(book)[0],
        state,
        config.fin_arm,
        config.fin_bottom,
        wing.area,
        wing.span,
    )
    return config, wing, lateral, tail, fin, fin_lateral


def _solve_aircraft(book, state):
    config, wing, lateral, tail, fin, fin_lateral = _solve_surfaces(book, state)
    result = evaluate(wing, lateral, tail, fin, fin_lateral, config, state)
    return result, config, wing, tail, fin


@button
def run_aircraft(book):
    result, _, _, tail, fin = _solve_aircraft(book, model.load_state(book))
    for key in ("coefficients", "longitudinal", "lateral", "modes"):
        pages.AIRCRAFT.write(book, key, result)
    pages.TAIL.write(book, "tail_result", tail)
    pages.TAIL.write(book, "fin_result", fin)


@button
def run_tail(book):
    *_, tail, fin, _ = _solve_surfaces(book, model.load_state(book))
    pages.TAIL.write(book, "tail_result", tail)
    pages.TAIL.write(book, "fin_result", fin)


@button
def run_dbox(book):
    _, ribs = model.load_fin(book)
    rudder = pages.TAIL.read(book, "rudder")
    ratios = linear_control_ratios(
        rudder["root_ratio"], rudder["tip_ratio"], len(ribs.chord) - 1
    )
    rows = []
    for position, chord, ratio in zip(ribs.station, ribs.chord, ratios):
        section = dbox_section(1000.0 * chord, ratio, rudder["naca"], rudder["skin"])
        rows.append({"position": position, **asdict(section)})
    pages.TAIL.write(book, "dbox", rows)


# ---------------------------------------------------------------- 全機解析


def _angles(book, key):
    r = pages.ANALYSIS.read(book, key)
    if r["step"] <= 0.0 or r["last"] < r["first"]:
        raise InputError("角度の範囲は、最小 ≦ 最大、刻み > 0 にしてください")
    return angle_range(r["first"], r["last"], r["step"])


def _settings(book, method):
    """(計算方法の表, 主翼を線形で計算するか)。method は sweep_method か trim_method。"""
    settings = pages.ANALYSIS.read(book, "settings")
    return settings, settings[method] == "線形"


@button
def run_plane_sweep(book):
    state = model.load_state(book)
    _, linear = _settings(book, "sweep_method")
    aircraft = model.load_model(book, state)
    points = sweep_plane_alpha(aircraft, state, _angles(book, "alpha"), linear)
    pages.ANALYSIS.write(book, "plane", points)


@button
def run_surface_sweeps(book):
    state = model.load_state(book)
    _, linear = _settings(book, "sweep_method")
    aircraft = model.load_model(book, state)
    alphas, betas = _angles(book, "alpha"), _angles(book, "beta")
    tail = sweep_tail_alpha(aircraft.tail, replace(state, elevator=0.0), alphas)
    fin_arm = aircraft.config.fin_arm
    fin = sweep_fin_beta(aircraft.fin, replace(state, rudder=0.0), fin_arm, betas)
    wing = sweep_wing_beta(aircraft.wing, aircraft.wing_data, state, betas, linear)
    for key, points in (("tail", tail), ("fin", fin), ("wing_beta", wing)):
        pages.ANALYSIS.write(book, key, points)


@button
def run_ground_effect(book):
    state = model.load_state(book)
    _, linear = _settings(book, "sweep_method")
    results, free = ground_effect(model.load_model(book, state), state, linear=linear)
    rows = [
        {
            "height": height,
            "cl": r.cl,
            "cdi": r.cdi,
            "cd": r.cd,
            "cl_ratio": r.cl / free.cl,
            "cdi_ratio": r.cdi / free.cdi,
        }
        for height, r in results.items()
    ]
    pages.ANALYSIS.write(book, "ground", rows)


def _trim(book, by_height):
    state = model.load_state(book)
    settings, linear = _settings(book, "trim_method")
    aircraft, *_ = _solve_aircraft(book, state)
    plane = model.load_model(book, state, aircraft.cm_elevator)
    options = {
        "by_cg_shift": settings["control"] == "重心移動",
        "alphas": _angles(book, "trim_alpha"),
        "linear": linear,
    }
    try:
        if by_height:
            points = trim_polar_by_height(plane, state, **options)
        else:
            points = {state.height: trim_polar(plane, state, **options)}
    except RuntimeError as error:
        raise InputError(f"{error}。迎角の範囲か、つり合わせ方を変えてください") from error
    rows = [
        {
            "height": height,
            "lift_drag": point.lift_drag,
            **asdict(point),
        }
        for height, line in points.items()
        for point in line
    ]
    pages.ANALYSIS.write(book, "trim_by_height" if by_height else "trim", rows)
    return points, settings


@button
def run_trim_polar(book):
    points, settings = _trim(book, by_height=False)
    (line,) = points.values()
    if not line:
        raise InputError("揚力係数が正になる迎角がありません")
    wind = settings["headwind"], settings["updraft"]
    best = best_glide(line, *wind)
    values = {**asdict(best), "path_angle": path_angle_in_wind(best, *wind)}
    pages.ANALYSIS.write(book, "best", values)


@button
def run_trim_by_height(book):
    _trim(book, by_height=True)


@button
def export_simulator(book):
    state = model.load_state(book)
    aircraft, config, wing, tail, _ = _solve_aircraft(book, state)
    values = pages.ANALYSIS.read(book, "simulator")
    parameters = simulator_parameters(
        name=values["name"],
        aircraft=aircraft,
        wing=wing,
        tail=tail,
        config=config,
        state=state,
        cg=(values["cg_x"], values["cg_y"], config.cg_height),
        max_cl=config.max_cl,
        pilot_neutral=values["pilot_neutral"],
    )
    path = _output_folder(book, "シミュレータ") / "シム用.csv"
    lines = [f"{name},{value:.10g}" for name, value in parameters]
    path.write_text("\n".join(lines) + "\n", encoding="cp932")
    return f"保存しました: {path}"


@button
def export_plane_file(book):
    state = model.load_state(book)
    aircraft, config, wing, tail, _ = _solve_aircraft(book, state)
    shift = cg_shift_derivatives(aircraft, wing, tail, config, state)
    samples = sample_forces(model.load_model(book, state), state)
    # シートは結果を1行ずらして近似しているが、ここでは新しく計算するので正しい対応にする
    rows = plane_rows(
        fit_forces(samples, shift_target=False), aircraft, wing, config, state, shift.cm
    )
    path = _output_folder(book, "NLFS") / "PLANE.txt"
    path.write_text(plane_text(rows), encoding="ascii")
    return f"保存しました: {path}"


# ---------------------------------------------------------------- 重量推算


@button
def copy_mass_properties(book):
    """重量推算シートの結果を、全機計算の入力に写す。機体とパイロットの重量は変えない。"""
    total = model.load_mass_properties(book)
    mass = pages.AIRCRAFT.block("mass")
    sheet = pages.AIRCRAFT.sheet(book)
    values = sheet.range(
        (mass.first_row, mass.column + 2), (mass.last_row, mass.column + 2)
    ).value
    current = {item.key: value for item, value in zip(mass.items, values)}
    current.update({k: getattr(total, k) for k in ("ixx", "iyy", "izz", "ixz")})
    current["cg_height"] = total.z
    mass.write(sheet, current)
    weights = [current[k] for k in ("airframe_mass", "pilot_mass")]
    if None not in weights and abs(sum(weights) - total.mass) > 0.01:
        return (
            f"重心の高さと慣性モーメントを写しました。部品の合計は {total.mass:.3f} kg、"
            f"機体とパイロットの合計は {sum(weights):.3f} kg で、一致していません。"
        )
    return "重心の高さと慣性モーメントを写しました。"


# ---------------------------------------------------------------- 桁の積層構成


def _active_spar(book):
    """ボタンを押したシートの (桁の名前, ページ)。桁のボタンは、どの桁でも同じ関数を呼ぶ。"""
    active = book.sheets.active.name
    for name, page in pages.SPARS.items():
        if page.name == active:
            return name, page
    raise InputError(f"桁のシートで実行してください（いまのシートは {active}）")


@button
def run_laminate(book):
    name, page = _active_spar(book)
    laminate = model.load_laminate(book, name)
    material, angles = laminate.material, laminate.angles
    stiffness = laminate_stiffness(material, angles)
    strength = compressive_strength(material, angles, laminate.digits)
    page.write(
        book,
        "result",
        {
            "count": len(angles),
            "thickness": 1.0e3 * stiffness.thickness,
            "ex": stiffness.ex,
            "gxy": stiffness.gxy,
            "strength": 1.0e-3 * strength,
        },
    )


# ---------------------------------------------------------------- 胴体


def _fuselage(book):
    points = pages.FUSELAGE.read(book, "points")
    if len(points["x"]) != 5:
        raise InputError("胴体構造の接合点は5つ入れてください")
    table = pages.FUSELAGE.read(book, "tubes")
    if len(table["name"]) != 4:
        raise InputError("胴体構造の部材は、横桁・上桁・胴接・胴体桁の4つを入れてください")
    tubes = []
    for i, name in enumerate(table["laminate"]):
        laminate = model.load_laminate(book, name)
        stiffness = laminate_stiffness(laminate.material, laminate.angles)
        sizes = {
            k: table[k][i]
            for k in ("inner_major", "axis_ratio", "taper", "plies", "plies_all_round")
        }
        tubes.append(FuselageTube(young=stiffness.ex, shear=stiffness.gxy, **sizes))
    pipe, tee, joint, body = tubes
    return fuselage_structure(
        FuselageSpec(
            layout=FuselageLayout(*(tuple(points[k]) for k in "xyz")),
            pipe=pipe,
            tee=tee,
            joint=joint,
            body=body,
            **pages.FUSELAGE.read(book, "settings"),
        )
    )


@button
def run_fuselage(book):
    result = _fuselage(book)
    items = pages.FUSELAGE.block("stations").items
    columns = {item.key: getattr(result, item.key) for item in items}
    rows = [dict(zip(columns, row)) for row in zip(*columns.values())]
    pages.FUSELAGE.write(book, "stations", rows)
    pages.FUSELAGE.write(book, "total", result)


@button
def run_fuselage_strength(book):
    names = pages.FUSELAGE.read(book, "tubes")["laminate"]
    body = model.load_laminate(book, names[3])
    tee = model.load_laminate(book, names[1])
    end = pages.FUSELAGE.read(book, "end")
    end["counted"] = None if end["counted"] is None else int(end["counted"])
    result = fuselage_bending_strength(body.material, body.angles, **end)
    pages.FUSELAGE.write(book, "end_result", result)
    torsion = pages.FUSELAGE.read(book, "tee")
    result = tee_torsion_strength(tee.material, tee.angles, **torsion)
    pages.FUSELAGE.write(book, "tee_result", result)


@button
def run_density_calibration(book):
    v = pages.FUSELAGE.read(book, "calibration")
    settings = pages.FUSELAGE.read(book, "settings")
    result = calibrate_density(
        thick_end=(v["thick_vertical"], v["thick_horizontal"]),
        thin_end=(v["thin_vertical"], v["thin_horizontal"]),
        length=v["length"],
        plies_all_round=v["plies_all_round"],
        plies_band=v["plies_band"],
        ply_thickness=settings["ply_thickness"],
        density=settings["density"],
        measured_masses=[v["measured_mass"]],
    )
    pages.FUSELAGE.write(book, "calibration_result", result)


# ---------------------------------------------------------------- カウル


def _cowl(book):
    v = pages.COWL.read(book, "input")
    if v["frame_count"] < 2 or v["divisions"] < 1:
        raise InputError("カウルのフレーム数は2以上、分割数は1以上にしてください")
    return cowl_frames(
        CowlSpec(
            side=model.airfoil_points(book, v["side"]),
            top=model.airfoil_points(book, v["top"]),
            chord=v["chord"],
            offset=(v["x"], v["y"], v["z"]),
            incidence=v["incidence"],
            frame_count=int(v["frame_count"]),
            divisions=int(v["divisions"]),
        )
    )


@button
def run_cowl(book):
    result = _cowl(book)
    rows = [
        {
            "number": i,
            "x": frame[0, 0],
            "half_width": frame[:, 1].max(),
            "upper": frame[:, 2].max(),
            "lower": frame[:, 2].min(),
        }
        for i, frame in enumerate(result.frames)
    ]
    pages.COWL.write(book, "frames", rows)
    pages.COWL.write(book, "result", result)
    folder = _output_folder(book, "カウル")
    paths = write_fusion_frames(result, folder)
    return f"フレーム {len(paths)} 枚を保存しました: {folder}"


# ---------------------------------------------------------------- マンドレル


def _mandrel_tables(book, page):
    t = page.read(book, "taper")
    e = page.read(book, "ends")
    taper = MandrelTaper(
        positions=(t["x1"], t["x2"]),
        radii=(
            (t["vertical1"], t["horizontal1"]),
            (t["vertical2"], t["horizontal2"]),
        ),
    )
    ends = SparEnds(
        finished=(e["thick"], e["thin"]),
        trim=(e["trim_thick"], e["trim_thin"]),
        margin=(e["margin_thick"], e["margin_thin"]),
    )
    stations = ends.stations()
    tables = {}
    for key in ("hot_wire", "bow"):
        size = page.read(book, key)
        step = size["length"] - size["tenon"]
        if step <= 0.0:
            raise InputError("マンドレル長さは、ほぞ長さより長くしてください")
        # 型の細端まで届く本数。差し込むほぞの分は長さに入らない
        need = stations[-1] - stations[0] - size["tenon"]
        count = max(1, math.ceil(round(need / step, 9)))
        tables[key] = mandrel_table(taper, ends, size["length"], count, size["tenon"])
    return taper, stations, tables


@button
def run_mandrel(book):
    _, page = _active_spar(book)
    taper, stations, tables = _mandrel_tables(book, page)
    names = ("型の太端", "積層の太端", "桁の太端", "桁の細端", "積層の細端", "型の細端")
    rows = [
        {"name": name, "x": x, "vertical": radius[0], "horizontal": radius[1]}
        for name, x, radius in zip(names, stations, taper.radius(stations))
    ]
    page.write(book, "stations", rows)
    for key, table in tables.items():
        block = page.block(f"{key}_table")
        values = np.column_stack([table.start, table.end, table.thick, table.thin])
        rows = [dict(zip((i.key for i in block.items), row)) for row in values]
        page.write(book, block.key, rows)


@button
def export_mandrel(book):
    spar, page = _active_spar(book)
    *_, tables = _mandrel_tables(book, page)
    project = model.load_project_name(book)
    folder = _output_folder(book, f"マンドレル_{spar}")
    for key, label, separator in (("hot_wire", "NC熱線", "-"), ("bow", "弓熱線", "")):
        target = folder / label
        target.mkdir()
        write_mandrel_csv(tables[key], project, spar, target, separator)
    return f"保存しました: {folder}"


# ---------------------------------------------------------------- プリプレグ


def _prepreg(book, page):
    v = page.read(book, "cut")
    table = page.read(book, "plies")
    if None in table["pieces_around"]:
        row = table["pieces_around"].index(None) + 1
        raise InputError(f"{page.name} の「積層」の {row} 行目の 周方向の分割数 が空欄です")
    thickness = page.read(book, "material")["thickness"]
    mandrel = SparMandrel(
        v["length"], (v["root_minor"], v["root_major"]), (v["tip_minor"], v["tip_major"])
    )
    plies = [
        PlyLayout(angle, kind == "オビ", around, None if along is None else int(along))
        for angle, kind, around, along in zip(*table.values())
    ]
    settings = CutSettings(v["overlap_axial"], v["overlap_around"], v["sheet_width"])
    return mandrel, plies, settings, ply_widths(
        mandrel, plies, thickness, settings
    )


@button
def run_prepreg(book):
    _, page = _active_spar(book)
    *_, widths = _prepreg(book, page)
    columns = asdict(widths)
    rows = [dict(zip(columns, row)) for row in zip(*columns.values())]
    page.write(book, "widths", rows)


@button
def export_prepreg(book):
    spar, page = _active_spar(book)
    mandrel, plies, settings, widths = _prepreg(book, page)
    folder = _output_folder(book, f"プリプレグ_{spar}")
    write_cut_sheets(cut_lines(mandrel, plies, widths, settings), folder)
    return f"保存しました: {folder}"


# ---------------------------------------------------------------- 外部出力

_EXPORT_KINDS = ("XFLR5", "Fusion")


def _record(book, kind, folder, count):
    """出力した場所をシートに残す。種類ごとに1行を使う。"""
    block = pages.EXPORT.block("files")
    first = block.first_row + _EXPORT_KINDS.index(kind)
    sheet = pages.EXPORT.sheet(book)
    sheet.range((first, block.column), (first, block.last_column)).value = [
        [kind, str(folder), count]
    ]
    return f"{count} 個のファイルを保存しました: {folder}"


@button
def export_xflr5(book):
    settings = pages.EXPORT.read(book, "settings")
    spar = model.load_spar_position(book)
    sections, y, z = [], 0.0, 0.0
    table = model.load_wing_sections(book)
    for i, section in enumerate(table):
        if i:
            before = table[i - 1]
            length = section.position - before.position
            y += length * math.cos(math.radians(before.dihedral))
            z += length * math.sin(math.radians(before.dihedral))
        foil = model.sheet_airfoil_name(book, section.foil).rsplit(".", 1)[0]
        sections.append(
            XflrSection(
                y=y,
                z=z,
                chord=section.chord,
                offset=-section.chord * spar,
                twist=section.incidence,
                foil=foil,
                span_panels=int(settings["span_panels"]),
            )
        )
    folder = _output_folder(book, "XFLR5")
    text = xflr5_wing(settings["name"], sections, int(settings["chord_panels"]))
    path = folder / f"{settings['name']}.xwimp"
    path.write_text(text, encoding="utf-8")
    return _record(book, "XFLR5", folder, 1)


@button
def export_fusion(book):
    settings = pages.EXPORT.read(book, "settings")
    config, incidence = model.load_config(book)
    ribs = model.load_wing_ribs(book)
    spar = model.load_spar_position(book)
    used = np.flatnonzero(ribs.mixture.any(axis=0))
    foils = model.foil_points(book, [model.WING_FOILS[i] for i in used])
    wing = lifting_surface_sections(
        airfoils=np.tensordot(ribs.mixture[:, used], foils, axes=1),
        chord=ribs.chord,
        spar_position=spar,
        thickness=ribs.thickness,
        y=ribs.y,
        z=ribs.z,
        incidence=ribs.incidence,
        dihedral=ribs.dihedral,
    )
    geometry, tail_ribs = model.load_tail(book)
    (foil,) = model.foil_points(book, [model.TAIL_FOIL])
    count = len(tail_ribs.chord)
    tail = lifting_surface_sections(
        airfoils=[foil] * count,
        chord=tail_ribs.chord,
        spar_position=geometry.spar_position,
        thickness=_thickness(foil, geometry.spar_position),
        y=tail_ribs.station,
        z=np.full(count, settings["tail_height"]),
        incidence=np.full(count, incidence),
        x=config.tail_arm,
    )
    _, fin_ribs = model.load_fin(book)
    (foil,) = model.foil_points(book, [model.FIN_FOIL])
    fin = fin_sections(
        airfoil=foil,
        chord=fin_ribs.chord,
        leading_edge=fin_ribs.leading_edge,
        z=fin_ribs.station + config.fin_bottom_height,
        x=config.fin_arm,
    )
    folder = _output_folder(book, "Fusion")
    step = int(settings["point_step"])
    if step < 1:
        raise InputError("Fusion用座標の間引きは1以上にしてください")
    count = 0
    for sections, prefix in ((wing, "Wing"), (tail, "Tail"), (fin, "Fin")):
        # Fusion 360 の座標の読み込みは [cm]
        count += len(write_sections(100.0 * sections, prefix, folder, step))
    return _record(book, "Fusion", folder, count)


def _thickness(points, position):
    """翼厚比。points は resample の結果で、上面と下面の点が同じ x に並ぶ。"""
    upper, lower = points[: len(points) // 2 + 1][::-1], points[len(points) // 2 :]
    return float(
        np.interp(position, *upper.T) - np.interp(position, *lower.T)
    )


# ---------------------------------------------------------------- 三面図


@button
def export_three_view(book):
    aircraft, labels, scale, notes = three_view_data(book, _fuselage, _cowl)
    fixed = Path(book.fullname).parent / FIXED_FIGURES
    if not fixed.exists():
        fixed = None
        notes.append(f"固定図は重ねていません（{FIXED_FIGURES} がありません）")
    doc = draw_three_view(aircraft, labels, scale, fixed)
    path = _output_folder(book, "三面図") / f"{labels.name}_三面図.dxf"
    doc.saveas(path)
    save_pdf(doc, path.with_suffix(".pdf"), scale)
    return "\n".join([f"保存しました: {path.parent}", *notes])
