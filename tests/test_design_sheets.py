"""計算シートの配置と、ボタンの処理を確かめる。Excelは起動せず、値だけを読み書きする。"""

import shutil
from itertools import combinations
from pathlib import Path

import pytest
from fake_excel import FakeBook

import setup_sheets
import sheet_tools
from aircraft import excel_drawing as xd
from aircraft import excel_io as xl
from aircraft import excel_structure as xs
from design_sheets import actions, pages
from design_sheets.book import make_workbook
from design_sheets.initial import LAMINATE_NAMES, read_initial
from design_sheets.layout import Form, InputError

ROOT = Path(__file__).resolve().parent.parent
BUTTONS = [button for page in pages.PAGES for button in page.buttons]


def _open(tmp_path, monkeypatch, initial):
    """リポジトリのブックに計算シートを足したもの。出力は tmp_path に入る。"""
    shutil.copytree(ROOT / "Airfoil", tmp_path / "Airfoil")
    book = FakeBook(ROOT / "QX-26.xlsm")
    book.fullname = str(tmp_path / "QX-26.xlsm")
    book.add_sheets(make_workbook(initial))
    monkeypatch.setattr(actions.xw.Book, "caller", staticmethod(lambda: book))
    return book


@pytest.fixture
def workbook(tmp_path, monkeypatch, reference_book):
    initial = read_initial(reference_book)
    initial["カウル"]["input"].update(side="NACA 0012.dat", top="NACA 0009.dat")
    return _open(tmp_path, monkeypatch, initial)


@pytest.fixture
def empty_workbook(tmp_path, monkeypatch):
    return _open(tmp_path, monkeypatch, None)


def _area(block):
    last = block.column + 3 if isinstance(block, Form) else block.last_column
    return block.row, block.last_row, block.column, last


@pytest.mark.parametrize("page", pages.PAGES, ids=lambda page: page.name)
def test_tables_do_not_overlap(page):
    for a, b in combinations(page.blocks, 2):
        top1, bottom1, left1, right1 = _area(a)
        top2, bottom2, left2, right2 = _area(b)
        apart = bottom1 < top2 or bottom2 < top1 or right1 < left2 or right2 < left1
        assert apart, f"{a.title} と {b.title}"


def test_every_button_has_a_function():
    for button in BUTTONS:
        assert callable(getattr(actions, button.function))


def test_page_names_are_new_to_the_workbook():
    names = FakeBook(ROOT / "QX-26.xlsm").book.sheetnames
    assert not set(names) & {page.name for page in pages.PAGES}


def test_blank_inputs_are_reported_on_screen(empty_workbook):
    """入力がないときは、例外で止まらず、どこが空欄かを知らせる。"""
    for button in BUTTONS:
        count = len(empty_workbook.alerts)
        getattr(actions, button.function)()
        (mode, message), *rest = empty_workbook.alerts[count:]
        assert not rest and mode == "critical", button.caption
        assert "空欄" in message or "入力がありません" in message


def test_wrong_input_names_the_cell(workbook):
    pages.AIRCRAFT.sheet(workbook).range((9, 4)).value = "速い"
    with pytest.raises(InputError, match="全機計算 の「飛行条件」の 全機迎角"):
        pages.AIRCRAFT.read(workbook, "state")


def test_all_buttons_run(workbook):
    """時間のかかる NLFS 用の出力と、高度別ポーラーを除く。"""
    skipped = {"copy_mass_properties", "run_trim_by_height", "export_plane_file"}
    for button in BUTTONS:
        if button.function not in skipped:
            getattr(actions, button.function)()
    assert [m for mode, m in workbook.alerts if mode == "critical"] == []
    result = pages.AIRCRAFT.read(workbook, "coefficients")
    gravity = workbook.sheets["パラメーター"].range("D5").value
    balance = result["lift"] / gravity - result["mass"]
    assert result["excess_lift"] == pytest.approx(balance, rel=1e-9)


def test_mass_properties_match_the_source_workbook(workbook, reference_book):
    actions.run_mass_properties()
    total = pages.MASS.read(workbook, "total")
    for name, cell in xs.AIRCRAFT_MASS_CELLS.items():
        expected = reference_book.number(xs.WEIGHT, cell)
        assert total[name] == pytest.approx(expected, rel=1e-9, abs=1e-9)
    actions.copy_mass_properties()
    mass = pages.AIRCRAFT.read(workbook, "mass")
    assert mass["ixx"] == total["ixx"] and mass["cg_height"] == total["z"]


def test_laminates_match_the_source_workbook(workbook, reference_book):
    """胴体は、シートの板厚が壊れているので比べない。"""
    actions.run_laminates()
    result = pages.LAMINATE.read(workbook, "result")
    for sheet, name in LAMINATE_NAMES.items():
        if name == "胴体":
            continue
        ex = result["ex"][result["name"].index(name)]
        assert ex == pytest.approx(reference_book.number(sheet, "I26"), rel=1e-9)


def test_prepreg_widths_match_the_source_workbook(workbook, reference_book):
    actions.run_prepreg()
    widths = pages.PREPREG.read(workbook, "widths")
    sheet = next(s for s in xl.LAMINATES if xd.has_prepreg_result(reference_book, s))
    for values, row in zip(
        widths.values(), xd.read_prepreg_widths(reference_book, sheet)
    ):
        assert values == pytest.approx(list(row), rel=1e-9)


def test_only_ported_macros_are_reassigned():
    call = setup_sheets.moved_macro("QX-26.xlsm!createFilePulldown.addfileName")
    assert call == "'xlwings_reader.RunPythonScript \"sheet_tools\", \"update_airfoil_list\"'"
    assert setup_sheets.moved_macro("LLT_1") is None
    for function in setup_sheets.MOVED_MACROS.values():
        assert callable(getattr(sheet_tools, function))
