"""Excelのボタンから呼ぶ機能を、リポジトリのブックの保存値と比べる。"""

from pathlib import Path

import pytest
import sheet_tools
from fake_excel import FakeBook

from aircraft.tube_section import ellipse_tube

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def workbook(monkeypatch):
    book = FakeBook(ROOT / "QX-26.xlsm")
    monkeypatch.setattr(sheet_tools.xw.Book, "caller", staticmethod(lambda: book))
    return book


def test_spar_sections_are_written_next_to_the_sizes(workbook):
    """保存値は、いまの外径・内径になる前の計算結果なので、比較には使えない。"""
    sheet = workbook.sheets["主翼(桁)"]
    sheet_tools.update_spar_sections()
    last = 45 + int(sheet.range("D33").value)
    for row in (45, 80, last):
        tube = ellipse_tube(*sheet.range(f"F{row}:I{row}").value, 32766)
        written = sheet.range(f"J{row}:O{row}").value
        assert written[0] == tube.ix and written[3] == tube.area
        assert written[5] == tube.perimeter


def test_airfoil_geometry_matches_the_saved_values(workbook):
    """翼厚の保存値は、桁位置がいまの値になる前の計算結果なので比べない。"""
    workbook.activate("主翼翼型1")
    sheet = workbook.sheets.active
    saved = sheet.range("R14:R17").value
    sheet.range("R14").value = [[0.0]] * 4
    sheet_tools.update_airfoil_geometry()
    assert sheet.range("R14:R17").value == pytest.approx(saved, rel=1e-9)


def test_find_airfoil_ignores_spaces_and_extension(tmp_path):
    (tmp_path / "Airfoil").mkdir()
    (tmp_path / "Airfoil" / "QX 01.dat").write_text("")
    (tmp_path / "local.txt").write_text("")
    find = lambda name: sheet_tools.find_airfoil(tmp_path, name)  # noqa: E731
    assert find("　QX　 01.DAT ").name == "QX 01.dat"
    assert find("local").name == "local.txt"
    assert find("none") is None and find(None) is None


def test_repository_workbook_totals_and_spar_modulus(workbook):
    """重量の集計と、3番桁のヤング率の参照先（どちらも参照がずれていた）。"""
    weight = workbook.sheets["重量推算（慣性モーメント）"]
    masses = [weight.range(f"{column}18").value for column in "MNOPQ"]
    assert weight.range("L4").value == pytest.approx(sum(masses))
    wing_inertia = weight.range("M22").value
    assert weight.range("L8").value == pytest.approx(
        wing_inertia + masses[0] * weight.range("M21").value ** 2
    )
    spar = workbook.sheets["主翼(桁)"]
    assert spar.range("P104").value == pytest.approx(spar.range("G10").value)
    assert spar.range("P131").value == pytest.approx(spar.range("G10").value)
