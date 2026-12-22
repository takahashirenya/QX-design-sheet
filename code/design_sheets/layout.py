"""計算シートの部品。値の並びと位置だけを持ち、見た目は book.py で付ける。"""

from dataclasses import dataclass, field

import numpy as np


class InputError(ValueError):
    """シートの入力が足りない、または正しくない。内容はそのまま画面に出す。"""


@dataclass(frozen=True)
class Item:
    key: str
    label: str
    symbol: str = ""
    unit: str = "-"
    choices: tuple = ()  # 選べる値。空なら制限しない
    text: bool = False  # 文字で入力する項目か
    default: object = None
    optional: bool = False  # 空欄でもよいか


def _checked(value, item, where):
    """入力欄の値を確かめ、数値の項目は float にする。"""
    if value is None or value == "":
        if item.optional:
            return None
        raise InputError(f"{where} が空欄です")
    if item.choices and value not in item.choices:
        raise InputError(f"{where} は {'、'.join(item.choices)} から選んでください")
    if item.choices or item.text:
        return str(value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputError(f"{where} が数値ではありません（{value}）")
    return float(value)


def _plain(value):
    """セルに書ける値にする。計算できなかった値（nan など）は空欄にする。"""
    if isinstance(value, (str, bool)) or value is None:
        return value
    value = float(value)
    return value if np.isfinite(value) else None


@dataclass(frozen=True)
class Form:
    """名・記号・値・単位を縦に並べた表。(row, column) は表題のセル。"""

    key: str
    title: str
    items: tuple
    row: int
    column: int
    output: bool = False

    @property
    def first_row(self):
        return self.row + 2

    @property
    def last_row(self):
        return self.first_row + len(self.items) - 1

    def _values(self, sheet):
        column = self.column + 2
        return sheet.range((self.first_row, column), (self.last_row, column))

    def read(self, sheet):
        """{項目: 値}"""
        values = self._values(sheet).value
        if len(self.items) == 1:
            values = [values]
        return {
            item.key: _checked(value, item, f"{sheet.name} の「{self.title}」の {item.label}")
            for item, value in zip(self.items, values)
        }

    def write(self, sheet, values):
        """values は辞書か、項目と同じ名前の属性を持つもの。"""
        get = values.get if isinstance(values, dict) else lambda k: getattr(values, k)
        self._values(sheet).value = [[_plain(get(item.key))] for item in self.items]


@dataclass(frozen=True)
class Grid:
    """1行に1件ずつ並べる表。(row, column) は表題のセルで、値は3行下から始まる。"""

    key: str
    title: str
    items: tuple
    row: int
    column: int
    rows: int  # 用意する行数
    output: bool = False

    @property
    def first_row(self):
        return self.row + 3

    @property
    def last_row(self):
        return self.first_row + self.rows - 1

    @property
    def last_column(self):
        return self.column + len(self.items) - 1

    def _values(self, sheet):
        return sheet.range(
            (self.first_row, self.column), (self.last_row, self.last_column)
        )

    def read(self, sheet):
        """{項目: 値の並び}。最初の列が空欄の行より下は読まない。"""
        rows = []
        for i, row in enumerate(self._values(sheet).value):
            if row[0] in (None, ""):
                break
            where = f"{sheet.name} の「{self.title}」の {i + 1} 行目の"
            rows.append(
                [_checked(v, item, f"{where} {item.label}") for item, v in zip(self.items, row)]
            )
        if not rows:
            raise InputError(f"{sheet.name} の「{self.title}」に入力がありません")
        return {
            item.key: list(column) for item, column in zip(self.items, zip(*rows))
        }

    def write(self, sheet, rows):
        """rows は、辞書か、項目と同じ名前の属性を持つものの並び。余った行は空欄にする。"""
        rows = list(rows)
        if len(rows) > self.rows:
            raise InputError(
                f"{sheet.name} の「{self.title}」は {self.rows} 行までです（{len(rows)} 行）"
            )
        table = []
        for row in rows:
            get = row.get if isinstance(row, dict) else lambda k, r=row: getattr(r, k)
            table.append([_plain(get(item.key)) for item in self.items])
        table += [[None] * len(self.items)] * (self.rows - len(rows))
        self._values(sheet).value = table


@dataclass(frozen=True)
class Button:
    caption: str
    function: str  # actions.py の関数名
    row: int
    column: int
    size: tuple = (110, 24)  # 幅と高さ [pt]


@dataclass(frozen=True)
class Chart:
    """表の列をグラフにする。ys の項目ごとに1本の線を描く。"""

    title: str
    grid: str
    x: str
    ys: tuple
    row: int
    column: int


@dataclass(frozen=True)
class Page:
    """1枚のシートに置く計算の部品。もとからあるシートの一部に置くこともある。"""

    name: str  # シート名
    title: str
    blocks: tuple
    buttons: tuple = ()
    charts: tuple = ()
    notes: tuple = field(default=())  # 表題の下に書く説明
    title_row: int = 2
    sections: tuple = ()  # 途中に置く見出し。(行, 見出し, 説明)

    def block(self, key):
        return next(b for b in self.blocks if b.key == key)

    def sheet(self, book):
        try:
            return book.sheets[self.name]
        except Exception as error:  # xlwings は、シートがないと COM の例外を出す
            raise InputError(
                f"シート「{self.name}」がありません。シート名が変わっていないか確かめてください"
            ) from error

    def read(self, book, key):
        return self.block(key).read(self.sheet(book))

    def write(self, book, key, values):
        self.block(key).write(self.sheet(book), values)
