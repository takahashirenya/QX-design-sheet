"""シートの値から、計算に渡す機体の情報を作る。

主翼は、リポジトリのブックにあるシート（主翼(平面形結果)、主翼(型紙出力) など）から読む。
"""

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import LLT
from aircraft.airfoil_shape import (
    airfoil_shape,
    fit_camber,
    read_coordinates,
    resample,
)
from aircraft.laminate import PlyMaterial
from aircraft.performance import AircraftModel
from aircraft.planform import SectionTable, rib_geometry
from aircraft.state import FlightState
from aircraft.tail_surface import AirfoilPolynomial, SurfaceGeometry
from aircraft.whole_aircraft import AircraftConfig, LateralDerivatives, SurfaceSummary
from design_sheets import pages
from design_sheets.layout import InputError
from sheet_tools import find_airfoil

ENVIRONMENT = "パラメーター"
WING_RESULT = "主翼(平面形結果)"
WING_RIBS = "主翼(型紙出力)"
WING_SPARS = "主翼(桁)"
WING_DRAWING = "三面図"
WING_FOILS = tuple(f"主翼翼型{i}" for i in range(1, 6))
TAIL_FOIL = "水平尾翼翼型"
FIN_FOIL = "垂直尾翼翼型"


def _environment(book, cell, name):
    return _cell(book, ENVIRONMENT, cell, name)


def _cell(book, sheet, cell, name):
    value = book.sheets[sheet].range(cell).value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"{sheet} の{name}（{cell}）が数値ではありません")
    return float(value)


def load_state(book):
    values = pages.AIRCRAFT.read(book, "state")
    return FlightState(
        density=_environment(book, "D4", "空気密度"),
        kinematic_viscosity=_environment(book, "D7", "動粘性係数"),
        **values,
    )


def load_config(book):
    """(AircraftConfig, 水平尾翼の取り付け角 [deg])"""
    values = {}
    for key in ("mass", "others", "tail", "body"):
        values.update(pages.AIRCRAFT.read(book, key))
    incidence = values.pop("tail_incidence")
    gravity = _environment(book, "D5", "重力加速度")
    return AircraftConfig(gravity=gravity, **values), incidence


# ---------------------------------------------------------------- 翼型


def airfoil_points(book, name):
    """Airfoil フォルダの座標。形は (点, xz)。"""
    path = find_airfoil(Path(book.fullname).parent, name)
    if path is None:
        raise InputError(f"翼型の座標ファイルが見つかりません（{name}）")
    return read_coordinates(path)


def sheet_airfoil_name(book, sheet):
    name = book.sheets[sheet].range("C3").value
    if not name:
        raise InputError(f"{sheet} の C3 で翼型を選んでください")
    return str(name)


def foil_points(book, sheets):
    """シートで選んだ翼型の座標。点の数をそろえて、混ぜられるようにする。"""
    return np.array(
        [resample(airfoil_points(book, sheet_airfoil_name(book, s))) for s in sheets]
    )


def _polynomial(book, sheet):
    """翼型シートにある、断面係数の近似式の係数（Cl, Cd, Cm の順）。空欄は0とみなす。"""
    rows = book.sheets[sheet].range("T5:AI7").value
    if rows[0][0] is None:
        raise InputError(f"{sheet} で「翼型性能近似」を実行してください")
    return AirfoilPolynomial(*(np.array([v or 0.0 for v in row]) for row in rows))


# ---------------------------------------------------------------- 尾翼


def _load_surface(book, key, foil):
    settings = pages.TAIL.read(book, key)
    sections = pages.TAIL.read(book, f"{key}_sections")
    position, chord = (np.array(sections[k]) for k in ("position", "chord"))
    if len(position) < 2 or position[0] != 0.0 or np.any(np.diff(position) < 0.0):
        raise InputError("尾翼の断面は、位置0から外側へ順に2つ以上入れてください")
    zero = np.zeros(len(position))
    table = SectionTable(position, chord, zero, zero, zero + 1.0, zero)
    ribs = rib_geometry(
        table, settings["spacing"], settings["spar_position"], both_sides=key == "tail"
    )
    shape = airfoil_shape(airfoil_points(book, sheet_airfoil_name(book, foil)), 0, 0, 1)
    geometry = SurfaceGeometry(
        chord_nodes=ribs.chord,
        dy=settings["spacing"],
        chord_div=int(settings["chord_div"]),
        spar_position=settings["spar_position"],
        ac_position=settings["ac_position"],
        camber=fit_camber(shape),
        airfoil=_polynomial(book, foil),
    )
    return geometry, ribs


def load_tail(book):
    """(SurfaceGeometry, RibGeometry)"""
    return _load_surface(book, "tail", TAIL_FOIL)


def load_fin(book):
    return _load_surface(book, "fin", FIN_FOIL)


# ---------------------------------------------------------------- 主翼


def load_spar_position(book):
    """主翼の桁の位置。前縁からの割合。"""
    return _cell(book, WING_RESULT, "J10", "桁位置")


def load_wing(book, state):
    """LLT.vlm_wing に渡す (Wing, data)。桁位置は LLT_result と同じセルを使う。"""
    values = LLT.read_from_excel(
        state.airspeed, state.alpha, state.height, wing_sheet_name=WING_RESULT
    )
    wing = values["Wing"]
    wing["hspar"] = load_spar_position(book)
    return wing, values["data"]


def wing_summary(specifications):
    """LLT の結果を、全機計算で使う (SurfaceSummary, LateralDerivatives) にする。"""
    s = specifications
    summary = SurfaceSummary(
        area=s["S"],
        span=s["b"],
        aspect_ratio=s["AR"],
        mac=s["chord_mac"],
        area_centroid=s["y_"],
        efficiency=s["e"],
        lift_slope=s["aw"],
        cl=s["CL"],
        cdp=s["Cdp"],
        cd=s["CD"],
        cm_ac=s["Cm_ac"],
        drag=s["Drag"],
        roll_moment=s["L_roll"],
        pitch_moment=s["M_pitch"],
        yaw_moment=s["N_yaw"],
    )
    lateral = LateralDerivatives(
        **{
            f"{axis}_{name}": s[f"{axis.capitalize()}{letter}"]
            for axis in ("cy", "cl", "cn")
            for name, letter in (("beta", "b"), ("p", "p"), ("r", "r"))
        }
    )
    return summary, lateral


def load_model(book, state, cm_elevator=math.nan):
    """条件を変えて繰り返し計算するための機体。"""
    wing, data = load_wing(book, state)
    config, incidence = load_config(book)
    fin = load_fin(book)[0]
    cowl_cm = (
        2.0
        * math.radians(state.alpha + config.cowl_incidence)
        * config.cowl_volume
        / (config.cowl_area * config.cowl_length)
    )
    return AircraftModel(
        wing=wing,
        wing_data=data,
        tail=load_tail(book)[0],
        fin=fin,
        config=config,
        tail_incidence=incidence,
        cowl_polynomial=fin.airfoil.cdp,
        cowl_cm=cowl_cm,
        cm_elevator=cm_elevator,
    )


@dataclass(frozen=True)
class WingRibs:
    """主翼のリブごとの寸法。配列は翼根から翼端の順で、長さは [m]。"""

    chord: np.ndarray
    leading_edge: np.ndarray  # 桁から前縁まで（前方が正）
    trailing_edge: np.ndarray
    y: np.ndarray
    z: np.ndarray
    incidence: np.ndarray  # [deg]
    dihedral: np.ndarray  # [deg]
    thickness: np.ndarray  # 翼厚比 [-]
    mixture: np.ndarray  # 主翼翼型1〜5の配合率。形は (リブ, 5)


def load_wing_ribs(book):
    result = book.sheets[WING_RESULT]
    count = int(result.range("C204").value) + 1
    last = 208 + count - 1
    chord, incidence, *mixture, dihedral, thickness = np.array(
        result.range(f"F208:N{last}").value, dtype=float
    ).T
    edges = np.array(
        book.sheets[WING_RIBS].range(f"AH51:AK{51 + count - 1}").value, dtype=float
    ).T
    return WingRibs(
        chord,
        *edges,
        incidence,
        dihedral,
        thickness / 100.0,
        np.array(mixture).T,
    )


@dataclass(frozen=True)
class WingSection:
    """主翼のテーパーの変わり目。"""

    position: float  # 桁に沿った位置 [m]
    dihedral: float  # 次の断面までの上反角 [deg]
    chord: float
    incidence: float
    foil: str  # 翼型のシート名


def load_half_ribs(book, count):
    """プランクまでの短いリブかどうかを、翼根から count 枚分読む。空欄は全長のリブとみなす。"""
    kinds = book.sheets[WING_DRAWING].range(f"H4:H{4 + count - 1}").value
    return np.array([kind == "half" for kind in kinds])


def load_plank_end(book):
    """プランクの上面の後端。前縁からの割合。"""
    return _cell(book, WING_FOILS[0], "R19", "プランクの後端")


def load_ribs_end(book):
    """リブを付ける範囲の外側の端。桁に沿った位置 [m]。"""
    return _cell(book, WING_SPARS, "G15", "リブ付けスパン")


def load_spars(book):
    """主翼の桁 0〜3番の (始まり [m], 終わり [m], 始まりの外径 [mm], 終わりの外径 [mm])。

    外径は長軸の値。隣の桁に差し込む部分も長さに含む。
    """
    table = {
        "0番": (("N", 6), ("N", 9)),
        "1番": (("R", 8), ("R", 11)),
        "2番": (("V", 10), ("V", 13)),
        "3番": (("Z", 12), ("Z", 14)),
    }
    spars = []
    for name, ends in table.items():
        positions = [_cell(book, WING_SPARS, f"M{row}", f"{name}の位置") for _, row in ends]
        sizes = [
            _cell(book, WING_SPARS, f"{column}{row}", f"{name}の外径") for column, row in ends
        ]
        spars.append((*positions, *sizes))
    return spars


def load_wing_sections(book):
    """長さ0の区間（同じ位置の続き）は除く。"""
    sections = []
    for row in book.sheets[WING_RESULT].range("C5:G14").value:
        if sections and (row[0] or 0.0) <= sections[-1].position:
            continue
        sections.append(WingSection(*(float(v or 0.0) for v in row[:4]), str(row[4])))
    return sections


# ---------------------------------------------------------------- 積層


@dataclass(frozen=True)
class Laminate:
    material: PlyMaterial
    angles: tuple  # 内側の層から [deg]
    digits: int


def load_laminates(book):
    """{部材: Laminate}"""
    materials = pages.LAMINATE.read(book, "material")
    plies = pages.LAMINATE.read(book, "plies")
    angles = {}
    for i, name in enumerate(plies["name"]):
        row = [plies[f"ply{k}"][i] for k in range(1, pages.PLIES + 1)]
        used = [v for v in row if v is not None]
        if not used or row[: len(used)] != used:
            raise InputError(f"積層構成の「{name}」は、1層目から空欄をあけずに入れてください")
        angles[name] = tuple(used)
    laminates = {}
    for i, name in enumerate(materials["name"]):
        if name not in angles:
            raise InputError(f"積層構成の「{name}」に積層角の行がありません")
        values = {k: v[i] for k, v in materials.items() if k not in ("name", "digits")}
        values["thickness"] *= 1.0e-3
        laminates[name] = Laminate(
            PlyMaterial(**values), angles[name], int(materials["digits"][i])
        )
    return laminates


def find_laminate(laminates, name):
    if name not in laminates:
        raise InputError(f"積層構成に「{name}」がありません")
    return laminates[name]
