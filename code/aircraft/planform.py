"""翼の平面形（主翼・水平尾翼・垂直尾翼シートの「平面形」と、リブごとの寸法）。

翼幅方向に区切った断面の表から、区間ごとの直線でコード長・取り付け角などを決める。
長さは [m]、角度は [deg]。翼幅方向の位置は桁に沿って測る（上反角を付ける前の値）。
"""

import math
from dataclasses import dataclass

import numpy as np


def round15(value):
    """有効15桁に丸める。Excelは比較や INT の前に、この桁数で丸め誤差を消している。"""
    return float(f"{value:.15g}")


def excel_floor(value):
    """Excelの INT。割り算の丸め誤差で1小さくならないよう、丸めてから切り捨てる。"""
    return math.floor(round15(value))


@dataclass(frozen=True)
class SectionTable:
    """平面形を決める断面の表。各配列は翼根から翼端の順。"""

    position: np.ndarray  # 翼幅方向の位置 [m]
    chord: np.ndarray  # コード長 [m]
    incidence: np.ndarray  # 取り付け角 [deg]
    dihedral: np.ndarray  # 上反角 [deg]。その断面から次の断面までの値
    mix1: np.ndarray  # 翼型1の配合率（垂直尾翼では常に1）
    mix2: np.ndarray  # 翼型2の配合率（垂直尾翼では舵面のコード比 cf/c）

    def _segments(self, values):
        """区間ごとの (傾き, 切片)。長さ0の区間は傾き0とする。"""
        x, y = self.position, values
        width = np.diff(x)
        slope = np.divide(np.diff(y), width, out=np.zeros(len(width)), where=width > 0)
        middle = (y[:-1] + y[1:]) / 2.0
        return slope, middle - slope * (x[:-1] + x[1:]) / 2.0

    def interpolate(self, name, position, segment):
        """リブの位置と、そのリブが属する区間の番号から値を求める。"""
        slope, intercept = self._segments(getattr(self, name))
        return slope[segment] * position + intercept[segment]


@dataclass(frozen=True)
class PlanformSummary:
    """片翼の表から求めた設計値。変形を考慮しない。"""

    area: float  # [m^2]
    span: float  # [m]
    mac: float  # 平均空力翼弦長 [m]
    area_centroid: float  # 片翼面積重心 y_ [m]

    @property
    def aspect_ratio(self):
        return self.span**2 / self.area


def summarize(table, both_sides=True):
    """平面形の代表値。both_sides=False は垂直尾翼のように片側だけの翼。

    平均空力翼弦長と面積重心の式は、垂直尾翼のシートでも左右対称翼と同じ「2/S」を使って
    いる。Excelに合わせるためそのままにしたので、垂直尾翼では正しい値の2倍になる。
    """
    x, c = table.position, table.chord
    slope, intercept = table._segments(c)
    x1, x2 = x[:-1], x[1:]
    sides = 2.0 if both_sides else 1.0
    area = sides * float(np.sum((c[:-1] + c[1:]) / 2.0 * (x2 - x1)))
    # 直線なので、2乗の積分は両端の値だけで決まる
    c1, c2 = slope * x1 + intercept, slope * x2 + intercept
    square = float(np.sum((c1 * c1 + c1 * c2 + c2 * c2) / 3.0 * (x2 - x1)))
    moment = float(
        np.sum(slope / 3.0 * (x2**3 - x1**3) + intercept / 2.0 * (x2**2 - x1**2))
    )
    return PlanformSummary(
        area=area,
        span=sides * float(x[-1]),
        mac=2.0 / area * square,
        area_centroid=2.0 / area * moment,
    )


@dataclass(frozen=True)
class RibGeometry:
    """リブごとの寸法。配列は翼根から翼端の順。"""

    station: np.ndarray  # 桁に沿ったリブ位置 [m]
    y: np.ndarray  # 投影面での位置 [m]
    z: np.ndarray  # 高さ [m]
    station_width: np.ndarray  # 次のリブまでの桁に沿った長さ [m]
    y_width: np.ndarray  # 次のリブまでの投影面での長さ [m]
    chord: np.ndarray  # [m]
    elliptic_chord: np.ndarray  # 同じ翼根コード長の楕円翼 [m]
    leading_edge: np.ndarray  # 桁から前縁までの距離 [m]（前方が正）
    trailing_edge: np.ndarray  # 桁から後縁までの距離 [m]（前方が正なので負）
    incidence: np.ndarray  # [deg]
    dihedral: np.ndarray  # [deg]
    mix1: np.ndarray
    mix2: np.ndarray


def rib_geometry(
    table, spacing, spar_position, offset=0.0, tip_station=None, both_sides=True
):
    """リブ間隔 [m] で翼を区切り、リブごとの寸法を求める。

    offset: 2枚目以降のリブ位置に足す長さ [m]（主翼は中央の補強分の 0.05）
    tip_station: 最も外側のリブの、さらに外側の端の位置 [m]。省略すると翼端のリブで終わる。
    """
    bounds = np.array([excel_floor(x / spacing) for x in table.position])
    count = int(bounds.max())
    number = np.arange(count + 1)
    station = spacing * number + offset
    station[0] = 0.0
    # 区間の番号は、リブの枚数で数えて決める
    segment = np.minimum(
        np.searchsorted(bounds[1:], number, side="right"), len(bounds) - 2
    )
    dihedral = table.dihedral[segment]
    end = station[-1] if tip_station is None else tip_station
    angle = np.radians(dihedral)
    # 最後のリブの外側にも、上反角0で1区間だけ延ばす
    step_y = np.append(np.cos(angle[1:]), 1.0) * spacing
    step_z = np.sin(angle[1:]) * spacing
    y = np.concatenate([[0.0], np.cumsum(step_y)])
    if tip_station is None:
        y[-1] = end
    chord = table.interpolate("chord", station, segment)
    summary = summarize(table, both_sides)
    half_span = summary.span / 2.0
    ellipse = np.sqrt(np.abs(1.0 - (station / half_span) ** 2))
    return RibGeometry(
        station=station,
        y=y[:-1],
        z=np.concatenate([[0.0], np.cumsum(step_z)]),
        station_width=np.diff(np.append(station, end)),
        y_width=np.diff(y),
        chord=chord,
        elliptic_chord=table.chord[0] * ellipse,
        leading_edge=chord * spar_position,
        trailing_edge=chord * spar_position - chord,
        incidence=table.interpolate("incidence", station, segment),
        dihedral=dihedral,
        mix1=table.interpolate("mix1", station, segment),
        mix2=table.interpolate("mix2", station, segment),
    )
