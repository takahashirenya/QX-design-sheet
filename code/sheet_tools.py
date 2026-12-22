"""Excelのボタンから呼ぶ、シートの補助機能。リポジトリのブックにあったVBAの移植。

VBA「楕円計算」「翼型幾何計算」「addfileName」「AddColumn」に対応する。どれも引数なしで、
呼び出し元のブックを読み書きする。
"""

import re
from pathlib import Path

import xlwings as xw

from aircraft.airfoil_shape import airfoil_shape, read_coordinates
from aircraft.tube_section import ellipse_tube

SPAR_SHEET = "主翼(桁)"
LIST_SHEET = "_DropdownData"
LIST_NAME = "FolderFileList"
# 翼型ファイルをプルダウンで選ぶセル
AIRFOIL_CELLS = (
    ("翼型設計", "S5"),
    ("主翼翼型1", "C3"),
    ("主翼翼型2", "C3"),
    ("主翼翼型3", "C3"),
    ("主翼翼型4", "C3"),
    ("主翼翼型5", "C3"),
    ("水平尾翼翼型", "C3"),
    ("垂直尾翼翼型", "C3"),
)


def _show(workbook, message, error=False):
    workbook.app.alert(
        message, title="設計シート", mode="critical" if error else "info"
    )


# ---------------------------------------------------------------- 桁の断面


def update_spar_sections():
    """主翼(桁)シートの外径・内径から、断面二次モーメントなどを求めて書き込む。"""
    workbook = xw.Book.caller()
    sheet = workbook.sheets[SPAR_SHEET]
    last = 45 + int(sheet.range("D33").value)
    divisions = int(sheet.range("D26").value)
    results = []
    for sizes in sheet.range(f"F45:I{last}").value:
        # 列は、外径の長半軸・短半軸、内径の長半軸・短半軸 [mm]
        tube = ellipse_tube(*sizes, divisions)
        results.append(
            [
                tube.ix,
                tube.iy,
                tube.torsion_constant,
                tube.area,
                tube.enclosed_area,
                tube.perimeter,
            ]
        )
    sheet.range("J45").value = results


# ---------------------------------------------------------------- 翼型


def find_airfoil(folder, name):
    """翼型名から座標ファイルを探す。名前の前後や途中の空白と、拡張子は整えて比べる。

    Airfoil フォルダの .dat、.txt、ブックと同じフォルダの .txt の順に探す。
    """
    name = re.sub(r"[ 　]+", " ", str(name or "")).strip()
    name = re.sub(r"\.(dat|txt)$", "", name, flags=re.IGNORECASE)
    if not name:
        return None
    airfoils = folder / "Airfoil"
    for path in (airfoils / f"{name}.dat", airfoils / f"{name}.txt", folder / f"{name}.txt"):
        if path.exists():
            return path
    return None


def update_airfoil_geometry():
    """開いている翼型シートの翼型について、全周・プランク長・面積・翼厚を書き込む。"""
    workbook = xw.Book.caller()
    sheet = workbook.sheets.active
    name = sheet.range("C3").value
    path = find_airfoil(Path(workbook.fullname).parent, name)
    if path is None:
        _show(workbook, f"翼型の座標ファイルが見つかりません（C3: {name}）", error=True)
        return
    settings = [cell or 0.0 for cell in sheet.range("R19:R21").value]
    shape = airfoil_shape(read_coordinates(path), *settings)
    sheet.range("R14").value = [
        [shape.perimeter],
        [shape.plank_length],
        [shape.cap_length],
        [shape.area],
        [shape.thickness],
    ]


def update_airfoil_list():
    """Airfoil フォルダのファイル名を集め、翼型を選ぶプルダウンを作り直す。"""
    workbook = xw.Book.caller()
    folder = Path(workbook.fullname).parent / "Airfoil"
    files = sorted(p for p in folder.glob("*") if p.is_file())
    if not files:
        _show(workbook, f"翼型ファイルがありません: {folder}", error=True)
        return
    names = [sheet.name for sheet in workbook.sheets]
    if LIST_SHEET not in names:
        workbook.sheets.add(LIST_SHEET, after=workbook.sheets[-1])
    data = workbook.sheets[LIST_SHEET]
    data.clear()
    data.range("A1").value = [["DisplayName", "FullPath"]] + [
        [p.name, str(p)] for p in files
    ]
    reference = f"='{LIST_SHEET}'!$A$2:$A${len(files) + 1}"
    if LIST_NAME in [name.name for name in workbook.names]:
        workbook.names[LIST_NAME].refers_to = reference
    else:
        workbook.names.add(LIST_NAME, reference)
    for sheet_name, address in AIRFOIL_CELLS:
        validation = workbook.sheets[sheet_name].range(address).api.Validation
        validation.Delete()
        # 3: リスト、1: 停止、1: 範囲内（Excelの定数）
        validation.Add(3, 1, 1, f"={LIST_NAME}")
        validation.IgnoreBlank = True
        validation.InCellDropdown = True
        validation.ShowError = False
    data.api.Visible = 2  # 「再表示」の一覧にも出さない
    _show(workbook, f"翼型ファイル {len(files)} 件をプルダウンに設定しました。")


# ---------------------------------------------------------------- 列の追加


def insert_column():
    """開いているシートのF列に、右隣と同じ書式の空の列を入れる（3〜106行目）。"""
    sheet = xw.Book.caller().sheets.active
    sheet.range("F3:ZZ106").api.Cut(sheet.range("G3").api)
    sheet.range("G3:G106").copy()
    sheet.range("F3").paste("formats")
    sheet.book.app.api.CutCopyMode = False
