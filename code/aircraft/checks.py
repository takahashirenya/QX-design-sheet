"""計算結果と、Excelに保存されている値の比較に使う共通の部品。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Check:
    """1項目の比較。許容差は、相対誤差と絶対誤差のどちらかに入ればよい。"""

    name: str
    value: float
    expected: float
    relative: float = 1e-9
    absolute: float = 0.0

    @property
    def ok(self):
        limit = max(self.relative * abs(self.expected), self.absolute)
        return abs(self.value - self.expected) <= limit


def cells(book, label, sheet, result, addresses, relative=1e-9):
    """名前とセルの対応表をたどって、result の属性とセルの値を比べる。"""
    for name, cell in addresses.items():
        expected = book.number(sheet, cell)
        yield Check(f"{label} {name}", getattr(result, name), expected, relative)


def series(label, values, expected, relative=1e-9, scale=0.0):
    """並びを1つずつ比べる。scale は、0付近の丸め誤差を許すための基準の大きさ。"""
    if len(values) != len(expected):
        raise ValueError(f"{label}: 要素数が違います（{len(values)} と {len(expected)}）")
    for i, (value, reference) in enumerate(zip(values, expected)):
        yield Check(
            f"{label}[{i}]", float(value), float(reference), relative, scale * 1e-12
        )
