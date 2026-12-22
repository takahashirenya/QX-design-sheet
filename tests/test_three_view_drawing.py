"""三面図の出力。寸法は、設計値ではなく試験用に決めた値を使う。"""

import shutil
from dataclasses import replace
from pathlib import Path

import ezdxf
import numpy as np
import pytest

from aircraft import drawing
from fake_excel import FakeBook

ROOT = Path(__file__).resolve().parent.parent


def _foil():
    x = np.concatenate([np.linspace(1.0, 0.0, 21), np.linspace(0.0, 1.0, 21)[1:]])
    z = 0.24 * x * (1.0 - x) * np.sign(20.5 - np.arange(41))
    return np.column_stack([x, z])


def _aircraft(half_span=12.0):
    y = np.linspace(0.0, half_span, 81)
    chord = np.interp(y, [0.0, 0.5 * half_span, half_span], [1.0, 1.0, 0.4])
    fold = 0.6 * half_span
    z = np.maximum(y - fold, 0.0) * np.tan(np.radians(5.0))
    wing = drawing.WingShape(
        y=y,
        z=z,
        leading_edge=0.4 * chord,
        trailing_edge=-0.6 * chord,
        thickness=0.12 * chord,
        half_rib=(np.arange(81) > 40) & (np.arange(81) % 2 == 1),
        plank=0.7,
        stations=(0.0, 0.5 * half_span, 0.9 * half_span, half_span),
        fold=(fold, 5.0),
        ribs_end=0.9 * half_span,
        deflected=np.column_stack([0.99 * y, z + 0.005 * y**2]),
    )
    tail = drawing.TailShape(
        position=np.linspace(0.0, 1.5, 7),
        leading_edge=np.full(7, 0.15),
        trailing_edge=np.full(7, -0.45),
        arm=4.0,
        height=1.0,
        foil=_foil(),
    )
    fin = replace(tail, position=np.linspace(0.0, 0.9, 10), height=0.1, control=(0.6, 0.5))
    fin = replace(fin, leading_edge=np.full(10, 0.3), trailing_edge=np.full(10, -0.5))
    x = np.linspace(-1.5, 1.5, 31)
    size = 0.3 * np.sqrt(np.clip(1.0 - (x / 1.5) ** 2, 0.0, None))
    turn = np.linspace(0.0, np.pi, 19)
    stations = np.array([0.0, 0.2, 0.4, 4.3])
    section = 0.3 * np.column_stack([np.sin(turn), np.cos(turn)])
    return drawing.Aircraft(
        wing=wing,
        spars=(
            drawing.SparTube(0.0, 2.0, 120.0, 120.0),
            drawing.SparTube(1.5, half_span * 0.8, 130.0, 60.0),
        ),
        tail=tail,
        fin=fin,
        details=drawing.Details(1.5, 0.5, 0.9, 80.0, 50.0, 0.08, 35.0, 10.0, 15.0, 5.0),
        root_section=_foil() - [0.4, 0.0],
        end_section=0.5 * (_foil() - [0.4, 0.0]) + [0.0, 0.3],
        tip_section=0.4 * (_foil() - [0.4, 0.0]) + [0.0, 0.4],
        body=drawing.Body(
            x=stations,
            half_width=np.array([0.2, 0.15, 0.0, 0.0]),
            z=np.array([0.0, 0.3, 0.3, 0.3]),
            radius_z=np.array([0.05, 0.05, 0.05, 0.035]),
            radius_y=np.array([0.05, 0.05, 0.05, 0.035]),
            main_start=0.4,
        ),
        cowl=drawing.CowlShape(x, size, size, -size, section),
    )


LABELS = drawing.Labels(
    name="TEST-1",
    team="試験チーム",
    people=(("パイロット", "試験 太郎"),),
    specs=((("全幅", "24.0m"),), (("巡航速度", "10.00m/s"),)),
    control="ラダー",
    foils=(("翼根側", "FOIL", _foil()),),
    parts=((1, "桁", "CFRP"), (2, "カウル外皮", "発泡スチロール")),
)


def _measurements(doc):
    """長さの寸法の値 [mm]"""
    return {
        round(d.get_measurement())
        for d in doc.modelspace().query("DIMENSION")
        if d.dimtype == 0
    }


def _texts(doc):
    return {t.dxf.text for t in doc.modelspace().query("TEXT")}


def test_dimensions_follow_the_shape():
    aircraft = _aircraft()
    doc = drawing.draw_three_view(aircraft, LABELS)
    # 平面図の翼幅方向、コード長、尾翼、全長、カウル先端から桁
    assert {5250, 4800, 1200, 1000, 400, 3000, 600, 4000, 6500, 1500} <= _measurements(doc)
    assert "24000" in _texts(doc)  # 全幅
    longer = replace(aircraft, tail=replace(aircraft.tail, arm=4.4))
    assert 4400 in _measurements(drawing.draw_three_view(longer, LABELS))


def test_wing_outline_is_at_full_size_and_left_right_symmetric():
    aircraft = _aircraft(half_span=8.0)  # 右翼を切らずに描ける大きさ
    doc = drawing.draw_three_view(aircraft, LABELS)
    points = np.array(
        [p[:2] for e in doc.modelspace().query('LWPOLYLINE[layer=="外形"]') for p in e]
    )
    center = 25.0 * drawing.LEFT_TIP + 8000.0
    plan = points[(np.abs(points[:, 1] - 25.0 * drawing.PLAN_Y) < 700.0) & (points[:, 0] < 20000.0)]
    assert plan[:, 0].min() == pytest.approx(center - 8000.0)
    assert plan[:, 0].max() == pytest.approx(center + 8000.0)
    assert 16000 in _measurements(doc)


def test_right_wing_is_cut_before_the_side_view():
    doc = drawing.draw_three_view(_aircraft(), LABELS)
    limit = 25.0 * drawing.CUT_X
    ribs = [p[0] for e in doc.modelspace().query('LWPOLYLINE[layer=="リブ"]') for p in e]
    assert max(ribs) <= limit


@pytest.mark.parametrize(
    "change",
    [
        {"body": None, "cowl": None},
        {"cowl": None},
        {"body": None},
    ],
)
def test_draws_without_body_or_cowl(change):
    doc = drawing.draw_three_view(replace(_aircraft(), **change), LABELS)
    assert not doc.audit().errors


def test_draws_a_wing_without_dihedral():
    aircraft = _aircraft()
    flat = replace(aircraft.wing, fold=None, z=np.zeros(81))
    doc = drawing.draw_three_view(replace(aircraft, wing=flat), LABELS)
    assert "上反部" not in _texts(doc)


def test_part_numbers_come_from_the_parts_table():
    assert "②" in _texts(drawing.draw_three_view(_aircraft(), LABELS))
    fewer = replace(LABELS, parts=LABELS.parts[:1])
    assert "②" not in _texts(drawing.draw_three_view(_aircraft(), fewer))


def test_fixed_figures_scale_with_the_sheet(tmp_path):
    source = ezdxf.new("R2018", units=4)
    source.modelspace().add_line((1000, 1000), (2000, 1000))
    source.saveas(tmp_path / "fixed.dxf")
    doc = drawing.draw_three_view(_aircraft(), LABELS, 50.0, tmp_path / "fixed.dxf")
    (insert,) = doc.modelspace().query("INSERT[name=='固定図']")
    (line,) = insert.virtual_entities()
    assert line.dxf.end.x == pytest.approx(4000.0)


def test_pdf_is_saved(tmp_path):
    doc = drawing.draw_three_view(_aircraft(), LABELS)
    drawing.save_pdf(doc, tmp_path / "a.pdf", 25.0)
    assert (tmp_path / "a.pdf").read_bytes().startswith(b"%PDF")
    assert doc.styles.get(drawing.STYLE).dxf.font == drawing.FONT


# ---------------------------------------------------------------- ボタン


def test_button_writes_the_drawing(reference_book, tmp_path, monkeypatch):
    """ブックの値から、ボタンと同じ手順で DXF と PDF を作る。"""
    from aircraft import excel_fuselage as xf
    from design_sheets import actions
    from design_sheets.book import make_workbook
    from design_sheets.initial import read_initial

    shutil.copytree(ROOT / "Airfoil", tmp_path / "Airfoil")
    shutil.copy(ROOT / "QX-26.xlsm", tmp_path / "QX-26.xlsm")
    initial = read_initial(reference_book)
    cowl = xf.read_cowl(reference_book)
    for name in ("side", "top"):
        rows = "\n".join(f"{x} {z}" for x, z in getattr(cowl, name))
        (tmp_path / "Airfoil" / f"cowl_{name}.dat").write_text(f"{name}\n{rows}")
        initial["カウル"]["input"][name] = f"cowl_{name}.dat"
    initial["カウル"]["input"]["x"] = -1.7
    book = FakeBook(tmp_path / "QX-26.xlsm")
    book.add_sheets(make_workbook(initial))
    monkeypatch.setattr(actions.xw.Book, "caller", staticmethod(lambda: book))
    actions.export_three_view()

    ((mode, message),) = book.alerts
    assert mode == "info"
    assert "描いていません" not in message
    (path,) = tmp_path.rglob("*.dxf")
    assert path.with_suffix(".pdf").exists()
    doc = ezdxf.readfile(path)
    from design_sheets import model

    ribs = model.load_wing_ribs(book)
    assert f"{2000.0 * ribs.y[-1]:.0f}" in _texts(doc)
    assert round(1000.0 * model.load_config(book)[0].tail_arm) in _measurements(doc)
    assert round(1700.0) in _measurements(doc)
