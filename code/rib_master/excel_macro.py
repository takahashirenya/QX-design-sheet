"""Excelのボタンから呼び出す、引数なしのリブ型紙生成入口を提供する。"""

from .core import main as generate
from .environment_check import collect_environment_status
from .presets import TAIL_CONFIG, TAIL_LAYOUT, WING_CONFIG, WING_LAYOUT


def generate_wing_ribs() -> None:
    """主翼リブを生成する。VBAの RunPython からこの関数を呼び出す。"""
    generate(WING_CONFIG, WING_LAYOUT)


def generate_tail_ribs() -> None:
    """尾翼リブを生成する。VBAの RunPython からこの関数を呼び出す。"""
    generate(TAIL_CONFIG, TAIL_LAYOUT)


def check_environment() -> None:
    """Excelから実行し、他のPCでも生成できる環境かを表示する。"""
    import xlwings as xw

    workbook = xw.Book.caller()
    ok, message = collect_environment_status(workbook)
    workbook.app.alert(
        message,
        title="リブ型紙生成: 環境確認",
        buttons="ok",
        mode="info" if ok else "critical",
    )
