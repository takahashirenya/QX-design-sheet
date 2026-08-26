"""主翼リブ型紙生成の起動窓口。Excelの RunPython から呼び出す。"""

from LLT import FindWorkbookUpOne
import xlwings as xw

from .excel_macro import generate_wing_ribs


def main():
    """既存の主翼用入口をExcelボタン用の処理へ接続する。"""
    return generate_wing_ribs()


if __name__ == "__main__":
    wb = xw.Book(str(FindWorkbookUpOne("*.xlsm")))
    wb.set_mock_caller()
    main()
