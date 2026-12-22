"""Excelを起動せずに xlwings 用の読み込み関数を試すための、openpyxl による代用品。

ブックに保存されている計算結果（キャッシュ値）だけを返す。
"""

import numpy as np
import openpyxl


class FakeRange:
    def __init__(self, sheet, first, last=None):
        if isinstance(first, tuple):
            r1, c1 = first
            r2, c2 = last or first
            self.cells = [
                [sheet.cell(r, c).value for c in range(c1, c2 + 1)]
                for r in range(r1, r2 + 1)
            ]
        else:
            cells = sheet[first]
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


class FakeSheet:
    def __init__(self, sheet):
        self.sheet = sheet

    def range(self, first, last=None):
        return FakeRange(self.sheet, first, last)


class FakeBook:
    def __init__(self, path):
        self.book = openpyxl.load_workbook(path, data_only=True)

    @property
    def sheets(self):
        return self

    def __getitem__(self, name):
        return FakeSheet(self.book[name])
