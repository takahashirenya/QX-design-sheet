"""互換用の主翼リブ型紙生成起動窓口。処理本体は rib_master に移動済み。"""

from rib_master.wing import main


if __name__ == "__main__":
    from LLT import FindWorkbookUpOne
    import xlwings as xw

    wb = xw.Book(str(FindWorkbookUpOne("*.xlsm")))
    wb.set_mock_caller()
    main()
