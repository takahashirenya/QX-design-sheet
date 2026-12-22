"""配布する QX-26.xlsm に、計算シートとボタンがそろっていて、入っている値で動くことを確かめる。"""

import re
import shutil
import zipfile
from pathlib import Path

import openpyxl
import pytest
from fake_excel import FakeBook

from design_sheets import actions, pages
from design_sheets.book import INPUT_FILL, make_workbook

ROOT = Path(__file__).resolve().parent.parent
PATH = ROOT / "QX-26.xlsm"
SLOW = {"export_plane_file"}  # 約1分かかる


def _button_macros():
    """シート名ごとの、ボタンが呼ぶマクロの名前。"""
    macros = {}
    with zipfile.ZipFile(PATH) as package:
        book = package.read("xl/workbook.xml").decode()
        links = package.read("xl/_rels/workbook.xml.rels").decode()
        for name, link in re.findall(r'<sheet name="([^"]*)"[^>]*r:id="(\w+)"', book):
            (relation,) = re.findall(rf'<Relationship [^>]*Id="{link}"[^>]*>', links)
            part = re.search(r'Target="([^"]*)"', relation).group(1)
            sheet = package.read(f"xl/{part}").decode()
            macros[name] = re.findall(r'macro="\[0\]!([^"]*)"', sheet)
    return macros


def test_every_page_has_its_buttons():
    macros = _button_macros()
    for page in pages.PAGES:
        expected = [
            "Sheet_" + "".join(word.capitalize() for word in button.function.split("_"))
            for button in page.buttons
        ]
        assert macros[page.name] == expected, page.name
    # VBAから移したボタン
    assert macros["主翼(桁)"] == ["Sheet_UpdateSparSections"]


def test_pages_have_the_layout_of_the_code():
    """見出しと項目名の位置が、いまのコードの配置と同じこと。"""
    book = openpyxl.load_workbook(PATH)
    for sheet in make_workbook(None):
        for row in sheet.iter_rows():
            for cell in row:
                is_input = cell.fill.fgColor.rgb == INPUT_FILL.fgColor.rgb
                if isinstance(cell.value, str) and not is_input:
                    assert book[sheet.title][cell.coordinate].value == cell.value


def test_buttons_run_with_the_values_in_the_book(tmp_path, monkeypatch):
    shutil.copytree(ROOT / "Airfoil", tmp_path / "Airfoil")
    book = FakeBook(PATH)
    book.fullname = str(tmp_path / PATH.name)
    monkeypatch.setattr(actions.xw.Book, "caller", staticmethod(lambda: book))
    for page in pages.PAGES:
        for button in page.buttons:
            if button.function not in SLOW:
                book.activate(page.name)
                getattr(actions, button.function)()
    # 型紙やマンドレルの値がまだない桁は、どの欄が空欄かを知らせる
    problems = [message for mode, message in book.alerts if mode != "info"]
    spars = tuple(f"{page.name} の「" for page in pages.SPARS.values())
    assert all(m.startswith(spars) and m.endswith("空欄です") for m in problems), problems
    # 胴接と胴体桁は、型紙もマンドレルも計算できる
    assert not any(m.startswith(("胴接", "胴体桁")) for m in problems)
    results = pages.AIRCRAFT.read(book, "coefficients")
    assert all(value is not None for value in results.values())
