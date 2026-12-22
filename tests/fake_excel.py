"""Excelを起動せずに xlwings 用の関数を試すための、openpyxl による代用品。

読み込みでは、ブックに保存されている計算結果（キャッシュ値）を返す。書き込みは値だけで、
ファイルには保存しない。
"""

import numpy as np
import openpyxl


class FakeRange:
    def __init__(self, sheet, first, last=None):
        self.sheet = sheet
        if isinstance(first, tuple):
            r1, c1 = first
            r2, c2 = last or first
            self.row, self.column = first
            self.cells = [
                [sheet.cell(r, c).value for c in range(c1, c2 + 1)]
                for r in range(r1, r2 + 1)
            ]
        else:
            cells = sheet[first]
            self.row = openpyxl.utils.range_boundaries(first)[1]
            self.column = openpyxl.utils.range_boundaries(first)[0]
            if not isinstance(cells, tuple):
                cells = ((cells,),)
            self.cells = [[c.value for c in row] for row in cells]
        self.as_array = False

    def options(self, convert=None, **_):
        self.as_array = convert is np.array
        return self

    @property
    def value(self):
        rows, cols = len(self.cells), len(self.cells[0])
        if self.as_array:
            return np.array(self.cells, dtype=float)
        if rows == cols == 1:
            return self.cells[0][0]
        if rows == 1:
            return self.cells[0]
        if cols == 1:
            return [row[0] for row in self.cells]
        return self.cells

    @value.setter
    def value(self, values):
        rows = values if isinstance(values, (list, tuple)) else [[values]]
        if rows and not isinstance(rows[0], (list, tuple)):
            rows = [rows]
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                self.sheet.cell(self.row + i, self.column + j).value = value


class FakeSheet:
    def __init__(self, sheet):
        self.sheet = sheet

    @property
    def name(self):
        return self.sheet.title

    def range(self, first, last=None):
        return FakeRange(self.sheet, first, last)


class FakeBook:
    def __init__(self, path):
        self.book = openpyxl.load_workbook(path, data_only=True)
        self.fullname = str(path)
        self.app = self
        self.alerts = []

    def alert(self, message, title=None, mode="info"):
        self.alerts.append((mode, message))

    def add_sheets(self, workbook):
        """openpyxl のブックにあるシートの値を足す。同じ名前のシートは置き換える。"""
        for sheet in workbook:
            if sheet.title in self.book.sheetnames:
                del self.book[sheet.title]
            copy = self.book.create_sheet(sheet.title)
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.value is not None:
                        copy[cell.coordinate] = cell.value

    @property
    def sheets(self):
        return self

    @property
    def active(self):
        return FakeSheet(self.book.active)

    def activate(self, name):
        self.book.active = self.book[name]

    def __getitem__(self, name):
        return FakeSheet(self.book[name])
