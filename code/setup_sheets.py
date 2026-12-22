"""リポジトリのブックに計算シートとボタンを足す（Excelのある Windows PC で1回だけ実行する）。

使い方（リポジトリのフォルダで実行）:
    .venv\\Scripts\\python code\\setup_sheets.py [--source 移植元のブック] [--book 対象のブック]

- 初期値は --source に指定した移植元のブック（QX-26_20260721.xlsm）から読む。省略すると
  一般的な既定値だけを入れ、残りは空欄にする。
- すでにあるシートは変更しない。作り直すときは、そのシートを消してから実行する。
- 保存する前に、元のブックの控えを同じフォルダの Backup に作る。
"""

import argparse
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

import xlwings as xw

from aircraft.excel_io import Workbook
from design_sheets.book import make_workbook
from design_sheets.initial import read_initial
from design_sheets.pages import PAGES

MACRO = "xlwings_reader.RunPythonScript"
BUTTON_WIDTH, BUTTON_HEIGHT = 110, 24  # [pt]
# VBAのマクロを呼んでいるボタンのうち、同じ機能をPythonへ移したもの
MOVED_MACROS = {
    "楕円計算": "update_spar_sections",
    "翼型幾何計算": "update_airfoil_geometry",
    "addfilename": "update_airfoil_list",
}


def macro_call(module, function):
    """引数つきでVBAを呼ぶ、ボタンの OnAction の文字列。"""
    return f"'{MACRO} \"{module}\", \"{function}\"'"


def moved_macro(on_action):
    """移植したVBAを呼んでいる OnAction なら、代わりに使う文字列を返す。"""
    name = on_action.split("!")[-1].split(".")[-1].strip("'\" ").lower()
    function = MOVED_MACROS.get(name)
    return macro_call("sheet_tools", function) if function else None


def _add_buttons(sheet, page):
    for button in page.buttons:
        cell = sheet.range((button.row, button.column))
        shape = sheet.api.Buttons().Add(cell.left, cell.top, BUTTON_WIDTH, BUTTON_HEIGHT)
        shape.Caption = button.caption
        shape.OnAction = macro_call("design_sheets.actions", button.function)
        shape.Placement = 2  # セルの大きさを変えても、ボタンの大きさは変えない


def _reassign_buttons(workbook):
    """VBAのマクロを呼んでいたボタンを、Pythonの関数へつなぎ替える。"""
    changed = []
    for sheet in workbook.sheets:
        for shape in sheet.api.Shapes:
            try:
                current = shape.OnAction
            except Exception:  # OnAction を持たない図形がある
                continue
            new = moved_macro(current) if current else None
            if new:
                shape.OnAction = new
                changed.append(sheet.name)
    return changed


def add_sheets(workbook, template_path):
    """ひな形のブックから、まだないシートを写す。足したシートの名前を返す。"""
    names = {sheet.name for sheet in workbook.sheets}
    missing = [page for page in PAGES if page.name not in names]
    template = workbook.app.books.open(str(template_path))
    try:
        for page in missing:
            template.sheets[page.name].copy(after=workbook.sheets[-1])
            _add_buttons(workbook.sheets[page.name], page)
    finally:
        template.close()
    return [page.name for page in missing]


def _find_book(root):
    books = [p for p in root.glob("*.xlsm") if not p.name.startswith("~$")]
    if len(books) != 1:
        raise SystemExit(f"{root} の .xlsm が1つに決まりません。--book で指定してください")
    return books[0]


def _back_up(path):
    folder = path.parent / "Backup"
    folder.mkdir(exist_ok=True)
    copy = folder / f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}"
    shutil.copy2(path, copy)
    return copy


def main():
    parser = argparse.ArgumentParser(description="計算シートとボタンをブックに足す")
    parser.add_argument("--source", type=Path, help="初期値を読む移植元のブック")
    parser.add_argument("--book", type=Path, help="対象のブック（省略すると自動で探す）")
    args = parser.parse_args()
    path = (args.book or _find_book(Path(__file__).resolve().parent.parent)).resolve()

    initial = read_initial(Workbook(args.source)) if args.source else None
    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder) / "計算シート.xlsx"
        make_workbook(initial).save(template)
        copy = _back_up(path)
        workbook = xw.Book(str(path))
        added = add_sheets(workbook, template)
        changed = _reassign_buttons(workbook)
        workbook.save()
    print(f"控え: {copy}")
    print(f"足したシート: {'、'.join(added) or 'なし（すべてあります）'}")
    print(f"Pythonにつなぎ替えたボタン: {len(changed)} 個")


if __name__ == "__main__":
    main()
