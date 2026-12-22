"""移植元のExcelブックに保存されている計算結果との比較。"""

import math

import LLT
import pytest

from aircraft import compare
from aircraft import excel_io as xl

# 保存値のほうが古い、または元の数式が壊れている項目。理由は docs/porting.md に書いた。
KNOWN_DIFFERENCES = (
    "垂直尾翼積層構成(sht25) 最大合応力",
    "胴体積層構成(sht26) ",
    "水平翼型解析(sht12) ",
    "垂直翼型解析(sht13) thickness",
)


@pytest.mark.parametrize("title", compare.COMPARISONS)
def test_matches_excel(reference_book, title):
    checks = list(compare.COMPARISONS[title](reference_book))
    assert checks
    bad = [
        c for c in checks if not c.ok and not c.name.startswith(KNOWN_DIFFERENCES)
    ]
    assert not bad, bad[:10]


def test_wing_matches_vba_exactly_with_its_tip_angle_quirk(reference_book, monkeypatch):
    """右翼端の角度をVBAと同じ扱いにすると、主翼の結果は丸め誤差まで一致する。"""
    original = LLT.calculation_phi_theta

    def like_vba(*args, **kwargs):
        original(*args, **kwargs)
        kwargs["theta"][-1] = math.radians(kwargs["theta"][-1])
        kwargs["phi"][-1] = math.radians(kwargs["phi"][-1])

    monkeypatch.setattr(LLT, "calculation_phi_theta", like_vba)
    wing, state, data = xl.read_wing(reference_book)
    result = LLT.vlm_wing(wing, state, data, output_circulation_position=True)
    cells = dict(xl.WING_CELLS, L_roll="AR30", N_yaw="AR32")
    for name, cell in cells.items():
        expected = reference_book.number(xl.WING, cell)
        assert result["Specifications"][name] == pytest.approx(expected, rel=1e-9), name
