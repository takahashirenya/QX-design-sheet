"""桁の型（マンドレル）の寸法（胴体・胴接・2番桁マンドレル設計シートの移植）。

位置 x は0番桁の中心からの距離 [mm]。太さは半径 [mm] で、(縦軸, 横軸) の順に並べる。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MandrelTaper:
    """2か所の位置と太さで決まる、直線のテーパー。"""

    positions: tuple  # 基準にする2か所の x
    radii: tuple  # それぞれの位置の (縦軸, 横軸)

    @property
    def slope(self):
        (x1, x2), (r1, r2) = self.positions, np.asarray(self.radii)
        return (r2 - r1) / (x2 - x1)

    @property
    def intercept(self):
        """x = 0 まで延ばしたときの太さ。"""
        return np.asarray(self.radii[0]) - self.slope * self.positions[0]

    def radius(self, x):
        """位置 x の太さ。形は (…, 2)。"""
        return np.asarray(x, dtype=float)[..., None] * self.slope + self.intercept


@dataclass(frozen=True)
class SparEnds:
    """桁の両端。値はどれも (太端, 細端)。"""

    finished: tuple  # 切りそろえたあとの桁の端の x
    trim: tuple  # 切り落とす長さ
    margin: tuple  # 積層した範囲から、さらに型を延ばす長さ

    def stations(self):
        """型の太端、積層の太端、桁の太端、桁の細端、積層の細端、型の細端の x。"""
        thick, thin = self.finished
        laid = thick - self.trim[0], thin + self.trim[1]
        return np.array(
            [laid[0] - self.margin[0], laid[0], thick, thin, laid[1], laid[1] + self.margin[1]]
        )


@dataclass(frozen=True)
class MandrelTable:
    """つなぎ合わせる型の一覧。太端側から順に並べる。"""

    start: np.ndarray
    end: np.ndarray
    thick: np.ndarray  # 太端の太さ。形は (型の数, 2)
    thin: np.ndarray


def mandrel_table(taper, ends, length, count, tenon=0.0):
    """長さ length の型を count 本つなぐ。tenon は次の型に差し込むほぞの長さ。"""
    start = ends.stations()[0] + (length - tenon) * np.arange(count)
    end = start + length
    return MandrelTable(start, end, taper.radius(start), taper.radius(end))


def ellipse_outline(radii):
    """断面の輪郭。角度は横軸から測り、0.01 rad ごと。列は (横, 縦)。"""
    theta = np.arange(629) * 0.01
    vertical, horizontal = radii
    return np.stack([horizontal * np.cos(theta), vertical * np.sin(theta)], axis=1)


def joint_outer_radius(inner, plies, ply_thickness):
    """隣の桁を差し込む部分の外側の太さ（2番桁のシートの「1番外径」）。

    半径に板厚の2倍を足している。直径なら正しいが、半径に対しては板厚1枚分だけ大きい。
    Excelに合わせてそのまま残した。
    """
    return np.asarray(inner) + 2.0 * np.asarray(plies) * ply_thickness


def write_mandrel_csv(table, project, spar, folder, separator=""):
    """型1本ごとに、楕円を切るGコード作成ツール用のCSVを書き出し、パスを返す。

    ツールの仕様に合わせて、太さは100倍して書く。separator は桁名と番号の間の文字で、
    MDF型紙用は空、NC熱線用は "-"。

    胴体のNC熱線用だけは、VBAが太端の縦軸以外を弓熱線用の表から読んでいる。型の長さが
    違う表の値が混ざって実物と合わなくなるので、ここでは胴接と同じく1つの表にそろえた。
    """
    paths = []
    for i, values in enumerate(np.hstack([table.thick, table.thin]), start=1):
        path = folder / f"{project}_{spar}_{i}_ellipse.csv"
        row = ",".join([f"{spar}{separator}{i}", *(f"{100.0 * v:.10g}" for v in values)])
        text = f"名前,太端縦軸,太端横軸,細端縦軸,細端横軸\n{row}\n"
        path.write_text(text, encoding="cp932", newline="\r\n")
        paths.append(path)
    return paths
