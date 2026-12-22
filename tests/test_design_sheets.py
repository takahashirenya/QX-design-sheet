"""計算シートの配置と、ボタンの処理を確かめる。Excelは起動せず、値だけを読み書きする。"""

import shutil
from dataclasses import asdict
from itertools import combinations
from pathlib import Path

import pytest
from fake_excel import FakeBook

from aircraft import excel_drawing as xd
from aircraft.weight import MassProperties, combine
from design_sheets import actions, model, pages
from design_sheets.book import make_workbook
from design_sheets.initial import LAMINATE_SHEETS, MANDREL_SHEETS, read_initial
from design_sheets.layout import Form, InputError

ROOT = Path(__file__).resolve().parent.parent
BUTTONS = [(page, button) for page in pages.PAGES for button in page.buttons]


def _open(tmp_path, monkeypatch, initial):
    """リポジトリのブックの計算シートを、指定した初期値のものに置き換えたもの。出力は tmp_path に入る。"""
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
    for _, button in BUTTONS:
        assert callable(getattr(actions, button.function))


def test_blank_inputs_are_reported_on_screen(empty_workbook):
    """入力がないときは、例外で止まらず、どこが空欄かを知らせる。"""
    # 重量推算は、もとからあるシートに値がある
    for page, button in BUTTONS:
        if button.function == "copy_mass_properties":
            continue
        empty_workbook.activate(page.name)
        count = len(empty_workbook.alerts)
        getattr(actions, button.function)()
        (mode, message), *rest = empty_workbook.alerts[count:]
        assert not rest and mode == "critical", button.caption
        assert "空欄" in message or "入力がありません" in message


def test_wrong_input_names_the_cell(workbook):
    pages.AIRCRAFT.sheet(workbook).range((36, 4)).value = "速い"
    with pytest.raises(InputError, match="全機諸元 の「飛行条件」の 全機迎角"):
        pages.AIRCRAFT.read(workbook, "state")


def _has_values(book, page, button):
    """桁のページのうち、移植元に型紙やマンドレルの値がないものを見分ける。"""
    if page not in pages.SPARS.values():
        return True
    try:
        if "mandrel" in button.function:
            page.read(book, "taper"), page.read(book, "ends")
        if "prepreg" in button.function:
            page.read(book, "cut")
            return None not in page.read(book, "plies")["pieces_around"]
    except InputError:
        return False
    return True


def test_all_buttons_run(workbook):
    """時間のかかる NLFS 用の出力と、高度別ポーラーを除く。"""
    skipped = {"copy_mass_properties", "run_trim_by_height", "export_plane_file"}
    blank = [(page, b) for page, b in BUTTONS if not _has_values(workbook, page, b)]
    for page, button in BUTTONS:
        if button.function not in skipped and (page, button) not in blank:
            workbook.activate(page.name)
            getattr(actions, button.function)()
    assert [m for mode, m in workbook.alerts if mode == "critical"] == []
    result = pages.AIRCRAFT.read(workbook, "coefficients")
    gravity = workbook.sheets["パラメーター"].range("D5").value
    balance = result["lift"] / gravity - result["mass"]
    assert result["excess_lift"] == pytest.approx(balance, rel=1e-9)


def test_weight_sheet_totals_match_the_calculation(workbook):
    """重量推算シートの数式の結果を、部品の欄から計算した値と比べる。"""
    columns = workbook.sheets[model.WEIGHT].range("M18:Q27").value
    parts = [MassProperties(*(value or 0.0 for value in part)) for part in zip(*columns)]
    expected, total = combine(parts), model.load_mass_properties(workbook)
    for name, value in asdict(expected).items():
        assert getattr(total, name) == pytest.approx(value, rel=1e-9, abs=1e-9), name
    actions.copy_mass_properties()
    mass = pages.AIRCRAFT.read(workbook, "mass")
    assert mass["ixx"] == total.ixx and mass["cg_height"] == total.z


def test_laminates_match_the_source_workbook(workbook, reference_book):
    """胴体は、シートの板厚が壊れているので比べない。"""
    for name, sheet in LAMINATE_SHEETS.items():
        page = pages.SPARS[name]
        workbook.activate(page.name)
        actions.run_laminate()
        if name != "胴体":
            ex = page.read(workbook, "result")["ex"]
            assert ex == pytest.approx(reference_book.number(sheet, "I26"), rel=1e-9)


def test_prepreg_widths_match_the_source_workbook(workbook, reference_book):
    checked = []
    for name, sheet in LAMINATE_SHEETS.items():
        if not xd.has_prepreg_result(reference_book, sheet):
            continue
        page = pages.SPARS[name]
        workbook.activate(page.name)
        actions.run_prepreg()
        widths = page.read(workbook, "widths")
        for values, row in zip(
            widths.values(), xd.read_prepreg_widths(reference_book, sheet)
        ):
            assert values == pytest.approx(list(row), rel=1e-9), name
        checked.append(name)
    assert checked == ["1番", "3番", "胴接", "胴体"]


def test_mandrel_stations_match_the_source_workbook(workbook, reference_book):
    for name, sheet in MANDREL_SHEETS.items():
        page = pages.SPARS[name]
        workbook.activate(page.name)
        actions.run_mandrel()
        result = page.read(workbook, "stations")
        expected = xd.read_mandrel_stations(reference_book, sheet)
        for key, row in zip(("x", "vertical", "horizontal"), expected):
            assert result[key] == pytest.approx(list(row), rel=1e-9), name


def test_spar_buttons_need_a_spar_sheet(workbook):
    workbook.activate("パラメーター")
    actions.run_laminate()
    ((mode, message),) = workbook.alerts
    assert mode == "critical" and "パラメーター" in message
