"""シミュレータ用の出力と解析シートとの対応。セル番地は excel_ で始まるファイルだけに書く。"""

from aircraft.excel_io import PLANE_ANALYSIS

SIMULATOR = "シム用"
WEIGHT = "機体重量(sht30)"

CG_SHIFT_CELLS = {
    "cm": "P54",
    "cm_alpha": "P55",
    "cm_q": "P56",
    "cm_alpha_dot": "P57",
    "m_alpha": "P58",
    "m_q": "P59",
    "m_alpha_dot": "P60",
    "m": "P61",
}


def read_plane_rows(book):
    """全機解析シートにある、PLANE.txt の元になる表。多項式の3行は含めない。"""
    before = book.block(PLANE_ANALYSIS, "CE44:CU48")
    after = book.block(PLANE_ANALYSIS, "CE52:CU55")
    return before, after


def read_simulator_inputs(book):
    """シム用シートに必要な、ほかの計算結果にない値。"""
    n = lambda address: book.number(WEIGHT, address)  # noqa: E731
    return {
        "name": book.text(SIMULATOR, "A1"),
        "cg": (n("O6"), n("O7"), n("O8")),
        "max_cl": book.number("主翼翼型1解析(sht10)", "N21"),
        "pilot_neutral": -n("T19"),
    }


def read_simulator_sheet(book):
    """シム用シートの (名前, 値)。"""
    return [
        (book.text(SIMULATOR, f"A{row}"), book.number(SIMULATOR, f"B{row}"))
        for row in range(1, 44)
    ]
