"""型紙・マンドレル・図面用の出力に使うシートとの対応。

セル番地は excel_ で始まるファイルだけに書く。
"""

from dataclasses import dataclass

import numpy as np
from openpyxl.utils import column_index_from_string, get_column_letter

from aircraft.excel_io import (
    AIRCRAFT,
    FIN,
    FIN_AIRFOIL,
    FIRST_ROW,
    TAIL,
    WING,
)
from aircraft.excel_structure import TAIL_AIRFOIL, WING_AIRFOILS
from aircraft.mandrel import MandrelTaper, SparEnds
from aircraft.outline import XflrSection
from aircraft.prepreg import CutSettings, PlyLayout, SparMandrel
from aircraft.tail_surface import AirfoilPolynomial

THREE_VIEW = "三面図"
FUSELAGE = "胴体構造計算(sht17)"
COWL = "カウル(sht18)"
AIRFOIL_SHEETS = (*WING_AIRFOILS, TAIL_AIRFOIL, FIN_AIRFOIL)


def has_prepreg_result(book, sheet):
    """型紙の入力がそろっていて、マクロを実行した結果が残っているか。"""
    if book.number(sheet, "D43") == 0.0:
        return False
    last = _ply_columns(book, sheet)[-1]
    return all(book.number(sheet, f"{last}{row}") != 0.0 for row in (27, 30, 32))


def _ply_columns(book, sheet):
    count = int(book.number(sheet, "I29"))
    return [get_column_letter(24 + i) for i in range(count)]


def read_prepreg(book, sheet):
    """型紙の計算 ply_widths・cut_lines の引数を返す。"""
    n = lambda address: book.number(sheet, address)  # noqa: E731
    plies = [
        PlyLayout(
            angle=n(f"{c}4"),
            band=book.text(sheet, f"{c}26") == "オビ",
            pieces_around=n(f"{c}32"),
            pieces_along=int(n(f"{c}31")),
        )
        for c in _ply_columns(book, sheet)
    ]
    return {
        "mandrel": SparMandrel(n("D43"), (n("D44"), n("D45")), (n("D46"), n("D47"))),
        "plies": plies,
        "thickness": n("D19"),
        "settings": CutSettings(n("D48"), n("D49"), n("D50")),
    }


def read_prepreg_widths(book, sheet):
    """保存されている周長と幅。行は (根元の周長, 先の周長, 根元の幅, 先の幅)。"""
    last = _ply_columns(book, sheet)[-1]
    return book.block(sheet, f"X27:{last}30")


# ---------------------------------------------------------------- マンドレル


@dataclass(frozen=True)
class MandrelSheet:
    """マンドレル設計シートの配置。"""

    name: str
    row: int  # 「位置x」の行。その下に縦軸、横軸の太さが並ぶ
    references: str  # テーパーの基準にする2列
    finished: str  # 切りそろえたあとの太端と細端の列
    stations: str  # 型の太端から型の細端までの6列
    hot_wire: str  # NC熱線用の表の先頭（太端位置）の列
    bow: str  # 弓熱線用の表の先頭の列
    count: int  # 表に並んでいる型の数


MANDREL_SHEETS = (
    MandrelSheet("胴体マンドレル設計", 15, "GH", "FI", "DEFIJK", "O", "X", 14),
    MandrelSheet("胴接マンドレル設計", 15, "FG", "FG", "DEFGHI", "O", "X", 14),
    MandrelSheet("2番桁マンドレル設計", 23, "FI", "FI", "DEFIJK", "R", "Z", 14),
)


def read_mandrel(book, sheet):
    """(テーパー, 桁の両端) を返す。"""
    n = lambda address: book.number(sheet.name, address)  # noqa: E731
    row = sheet.row
    taper = MandrelTaper(
        positions=tuple(n(f"{c}{row}") for c in sheet.references),
        radii=tuple((n(f"{c}{row + 1}"), n(f"{c}{row + 2}")) for c in sheet.references),
    )
    ends = SparEnds(
        finished=tuple(n(f"{c}{row}") for c in sheet.finished),
        trim=(n("B9"), n("B10")),
        margin=(n("E9"), n("E10")),
    )
    return taper, ends


def read_mandrel_stations(book, sheet):
    """6か所の (位置, 縦軸, 横軸)。形は (3, 6)。"""
    return np.array(
        [
            [book.number(sheet.name, f"{c}{sheet.row + i}") for c in sheet.stations]
            for i in range(3)
        ]
    )


def read_mandrel_lengths(book, sheet):
    """(NC熱線用, 弓熱線用) の (型の長さ, ほぞの長さ)。"""
    n = lambda address: book.number(sheet.name, address)  # noqa: E731
    return (n("H9"), n("K9")), (n("H10"), n("K10"))


def read_mandrel_tables(book, sheet):
    """(NC熱線用, 弓熱線用) の表。列は (太端位置, 細端位置, 太端の太さ, 細端の太さ)。"""
    last = 6 + sheet.count
    tables = []
    for first in (sheet.hot_wire, sheet.bow):
        start = column_index_from_string(first)
        end = get_column_letter(start + 5)
        tables.append(book.block(sheet.name, f"{first}7:{end}{last}"))
    return tables


SECOND_SPAR_JOINT = {"inner": "H24:H25", "plies": "G14:H14", "outer": "H30:H31"}


# ---------------------------------------------------------------- 翼型


def read_airfoil(book, sheet):
    """翼型の座標。列は (x, z)。"""
    count = 0
    while book.text(sheet, f"G{12 + count}") is not None:
        count += 1
    return book.block(sheet, f"G12:H{11 + count}")


def read_plank_settings(book, sheet):
    """(上面のプランク後端, 下面のプランク後端, 桁位置)。どれも x/c。"""
    return tuple(book.number(sheet, f"P{row}") for row in (17, 18, 19))


AIRFOIL_SHAPE_CELLS = {
    "perimeter": "P12",
    "plank_length": "P13",
    "cap_length": "P14",
    "area": "P15",
    "thickness": "P16",
}


def read_camber_line(book, sheet, count):
    return book.column(sheet, "J", count, first_row=12)


def read_camber_coefficients(book, sheet):
    return book.block(sheet, "AC3:AK3")[0]


@dataclass(frozen=True)
class PolarRange:
    """断面係数の近似に使う解析結果の範囲。"""

    foil: str
    alpha: tuple  # (最小, 最大) [deg]
    reynolds: tuple  # (最小, 最大, 刻み)


def read_polar_range(book, sheet):
    n = lambda address: book.number(sheet, address)  # noqa: E731
    return PolarRange(
        book.text(sheet, "X5"),
        (n("X3"), n("Y3")),
        (n("X4"), n("Y4"), n("Z4")),
    )


def read_airfoil_polynomial(book, sheet):
    return AirfoilPolynomial(*book.block(sheet, "G3:U5"))


# ---------------------------------------------------------------- 機体形状


def _ribs(book, sheet, letter):
    return book.column(sheet, letter, int(book.number(sheet, "D33")) + 1)


def read_xflr5(book):
    """XFLR5に渡す主翼。(ファイル名, 断面, コード方向の分割数) を返す。

    VBAは、いまの主翼シートとは1列ずれた場所を読んでいる（y の代わりに Cm、z の代わりに
    y、取り付け角の代わりに翼素間隔）。列が追加される前の配置のままと考えられるので、
    ここでは見出しに合う列を読む。
    """
    n = lambda address: book.number(WING, address)  # noqa: E731
    ribs = [int(n(f"M{row}")) for row in range(6, 14)]
    last = FIRST_ROW + ribs[-1] - 1
    sections = []
    for rib, after in zip(ribs, ribs[1:]):
        row = FIRST_ROW + rib
        foil = "D37" if n(f"K{row}") != 0.0 else "D38"
        sections.append(
            XflrSection(
                y=n(f"AC{row}"),
                z=n(f"AD{row}"),
                chord=n(f"P{row}"),
                offset=-n(f"Q{row}"),
                # 取り付け角はパネルごとの値なので、翼端では1つ内側の値を使う
                twist=n(f"AF{min(row, last)}"),
                foil=book.text(WING, foil),
                span_panels=after - rib,
            )
        )
    return book.text(WING, "D36"), sections, int(n("AR5"))


def read_tail_height(book):
    """水平尾翼の高さ [m]"""
    return book.number(AIRCRAFT, "S35")


def read_three_view(book):
    """三面図の計算 three_view の引数。"""
    n = lambda address: book.number(AIRCRAFT, address)  # noqa: E731
    ribs = lambda sheet, letters: tuple(_ribs(book, sheet, c) for c in letters)  # noqa: E731
    count = 0
    while book.text(FUSELAGE, f"F{FIRST_ROW + count}") is not None:
        count += 1
    body = tuple(book.column(FUSELAGE, c, count) for c in "EFG")
    fin = ribs(FIN, ("Q", "R", "AB"))
    return {
        "wing": ribs(WING, ("Q", "R", "AC", "AD")),
        "tail": ribs(TAIL, ("Q", "R", "AB")),
        "fin": (fin[0], fin[1], fin[2] + n("S34")),
        "body": body,
        "cowl_side": _cowl_outline(book, "AA", "AC"),
        "cowl_top": _cowl_outline(book, "AD", "AF"),
        "tail_arm": n("N4"),
        "fin_arm": n("N6"),
        "tail_height": read_tail_height(book),
    }


def _cowl_outline(book, first, last):
    row = 43
    while book.text(COWL, f"{first}{row}") is not None:
        row += 1
    points = book.block(COWL, f"{first}43:{last}{row - 1}")
    return points * np.array([-1.0, 1.0, 1.0])  # カウルシートの x は後方が正


THREE_VIEW_COLUMNS = {
    "主翼前縁 右": "A",
    "主翼後縁 右": "D",
    "主翼桁 右": "G",
    "主翼前縁 左": "J",
    "主翼後縁 左": "M",
    "主翼桁 左": "P",
    "水平尾翼前縁 右": "S",
    "水平尾翼後縁 右": "V",
    "水平尾翼桁 右": "Y",
    "水平尾翼前縁 左": "AB",
    "水平尾翼後縁 左": "AE",
    "水平尾翼桁 左": "AH",
    "垂直尾翼前縁": "AK",
    "垂直尾翼後縁": "AN",
    "胴体 右": "AQ",
    "胴体 左": "AT",
    "カウル側面": "AW",
    "カウル上面": "AZ",
    "主翼翼端 右": "BC",
    "主翼翼端 左": "BF",
    "水平尾翼翼端 右": "BI",
    "水平尾翼翼端 左": "BL",
    "垂直尾翼下端": "BO",
    "垂直尾翼上端": "BR",
}


def read_three_view_line(book, name, count):
    """三面図シートの線。線より下の行は最後の点の繰り返しなので、必要な数だけ読む。"""
    first = THREE_VIEW_COLUMNS[name]
    last = get_column_letter(column_index_from_string(first) + 2)
    count = min(count, 300)
    return book.block(THREE_VIEW, f"{first}5:{last}{4 + count}")


def read_fusion_wing(book):
    """主翼の lifting_surface_sections の引数。最後のリブは出力しない（VBAと同じ）。

    取り付け角と上反角は、VBAでは read_xflr5 と同じく1列ずれている（翼素間隔と取り付け角を
    読む）ので、見出しに合う列を読む。
    """
    ribs = lambda letter: _ribs(book, WING, letter)[:-1]  # noqa: E731
    foils = [read_airfoil(book, sheet) for sheet in WING_AIRFOILS]
    mixes = ribs("K"), ribs("L")
    return {
        "airfoils": sum(m[:, None, None] * foil for m, foil in zip(mixes, foils)),
        "chord": ribs("P"),
        "spar_position": book.number(WING, "D31"),
        "thickness": book.number(WING_AIRFOILS[0], "P16") / 100.0,
        "y": ribs("AC"),
        "z": ribs("AD"),
        "incidence": ribs("AF"),
        "dihedral": ribs("AG"),
    }


def read_fusion_tail(book):
    """水平尾翼の lifting_surface_sections の引数。"""
    ribs = lambda letter: _ribs(book, TAIL, letter)[:-1]  # noqa: E731
    chord = ribs("P")
    return {
        "airfoils": [read_airfoil(book, TAIL_AIRFOIL)] * len(chord),
        "chord": chord,
        "spar_position": book.number(TAIL, "D31"),
        "thickness": book.number(TAIL_AIRFOIL, "P16") / 100.0,
        "y": ribs("AB"),
        "z": np.full(len(chord), read_tail_height(book)),
        "incidence": ribs("I"),
        "x": book.number(TAIL, "BL27"),
    }


def read_fusion_fin(book):
    """垂直尾翼の fin_sections の引数。"""
    ribs = lambda letter: _ribs(book, FIN, letter)[:-1]  # noqa: E731
    return {
        "airfoil": read_airfoil(book, FIN_AIRFOIL),
        "chord": ribs("P"),
        "leading_edge": ribs("Q") - ribs("AS"),
        "z": ribs("AB") + book.number(AIRCRAFT, "S34"),
        "x": book.number(FIN, "BL27"),
    }
