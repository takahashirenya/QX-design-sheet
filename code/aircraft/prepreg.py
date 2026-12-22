"""桁のプリプレグの幅と、切り出し線（VBA「プリプレグカット周長計算」「〜シート出力」の移植）。

長さは [mm]、積層角は [deg] で桁の軸方向から測る。切り出し線の座標は、x がシートの
長手方向、y がシートの幅方向。
"""

import math
from dataclasses import dataclass

import numpy as np

ARC_DIVISIONS = 2**15 - 2  # 周長の計算に使う分割数


@dataclass(frozen=True)
class PlyLayout:
    """1枚の層。内側から順に並べる。"""

    angle: float  # 積層角 [deg]
    band: bool  # オビ（上下面だけの補強層）か
    pieces_around: float  # 周方向の分割数
    pieces_along: int | None = None  # 軸方向の分割数。None なら桁の長さから決める


@dataclass(frozen=True)
class SparMandrel:
    """積層する型の寸法。半径は楕円の (短半軸, 長半軸)。"""

    length: float
    root: tuple
    tip: tuple


@dataclass(frozen=True)
class CutSettings:
    overlap_axial: float  # 軸方向の重ねしろ
    overlap_around: float  # 周方向の重ねしろ
    sheet_width: float  # プリプレグシートの幅


@dataclass(frozen=True)
class PlyWidths:
    """層ごとの周長とプリプレグ幅。形は (層数,)。"""

    perimeter_root: np.ndarray
    perimeter_tip: np.ndarray
    width_root: np.ndarray
    width_tip: np.ndarray


def _quarter_arc(a, b, start=0.0):
    """短半軸 a・長半軸 b の楕円で、角度 start [rad] から長軸の端までの弧の長さ。

    VBAと同じく両端を含む分割数+1点を足すので、正確な値よりわずかに長い。
    """
    dtheta = (math.pi / 2.0 - start) / ARC_DIVISIONS
    theta = start + dtheta * np.arange(ARC_DIVISIONS + 1)
    x, y = a * np.cos(theta), b * np.sin(theta)
    phi = np.full_like(theta, math.pi / 2.0)
    inside = theta != 0.0
    phi[inside] = np.arctan(-((b / a) ** 2) * (x[inside] / y[inside]))
    ds = np.hypot(x, y) * dtheta
    ds[inside] /= np.cos(theta[inside] - math.pi / 2.0 - phi[inside])
    return float(ds.sum())


def _widths_at(radii, plies, thickness, overlap):
    """桁の一方の端での、層ごとの周長とプリプレグ幅。"""
    bands = sum(ply.band for ply in plies)
    a = radii[0] + (len(plies) - bands) * thickness
    b = radii[1] + len(plies) * thickness
    perimeter, width = np.zeros((2, len(plies)))
    pending = []  # 外側から見つかった、まだ計算していないオビ
    for i in reversed(range(len(plies))):
        if plies[i].band:
            pending.append(i)
            continue
        # オビは、重ねたオビの外形と、すぐ外側の層の楕円との交点までの幅にする
        for j, band in enumerate(pending):
            a_band = a + thickness
            b_band = b - (j + 0.1) * thickness
            x = math.sqrt(
                a**2
                * (1.0 - (b_band / b) ** 2)
                / (1.0 - (a / a_band * (b_band / b)) ** 2)
            )
            y = math.sqrt(b_band**2 - (b_band / a_band) ** 2 * x**2)
            perimeter[band] = 4.0 * _quarter_arc(a, b - thickness * j)
            width[band] = 2.0 * _quarter_arc(a, b, math.atan(y / x))
        b -= thickness * len(pending)
        pending = []
        perimeter[i] = 4.0 * _quarter_arc(a, b)
        width[i] = perimeter[i] / plies[i].pieces_around + overlap
        a -= thickness
        b -= thickness
    return perimeter, width


def ply_widths(mandrel, plies, thickness, settings):
    """層ごとの周長と、必要なプリプレグの幅を求める。thickness は1枚の厚さ。

    いちばん内側に続くオビは計算の対象にならず、0になる（VBAと同じ）。
    """
    root = _widths_at(mandrel.root, plies, thickness, settings.overlap_around)
    tip = _widths_at(mandrel.tip, plies, thickness, settings.overlap_around)
    return PlyWidths(root[0], tip[0], root[1], tip[1])


def axial_pieces(angle, length, sheet_width):
    """軸方向に何枚つなぐか。0度層は1枚で足りる。"""
    if angle == 0.0:
        return 1
    return math.ceil(length / (sheet_width / math.sin(math.radians(abs(angle)))))


def _straight_ply(start, root, tip, length, sheet_width, placed):
    """0度層の切り出し線。1周を2枚に分け、向きを逆にして並べる。"""
    x0, y0 = start
    taper = length * (root - tip) / (2.0 * length)
    end = x0 + length
    points = [
        (x0, y0),
        (end, y0 - taper),
        (end, y0 - taper - tip),
        (x0, y0 - root),
        (x0, y0),
        (x0, y0 - root),
        (end, y0 - root + taper),
        (end, y0 - root + taper - root),
        (x0, y0 - root - tip),
        (x0, y0 - root),
        (x0, y0 - root - tip),
    ]
    shift_x, shift_y = 0.0, 0.0
    if placed:  # 前の0度層と重ならないように下げる
        shift_y = -max(points[1][1] - placed[-4][1], 0.0)
    if abs(points[7][1]) > sheet_width:  # 幅に収まらなければ、長手方向に次の列へ送る
        shift_x, shift_y = length, shift_y - y0
    return [(x + shift_x, y + shift_y) for x, y in points]


def _angled_ply(start, angle, root, tip, length, pieces, settings):
    """斜めの層の切り出し線。シートを幅いっぱいに使い、軸方向に pieces 枚つなぐ。

    VBAのまま残した点: 桁の終わりの位置は、軸方向の枚数が偶数か奇数かで式が変わる
    はずだが、偶数用の式は2枚のときしか使われない（「div_L - 1 Mod 2」の優先順位の
    誤り）。4枚、6枚などでは、終わりの線の位置がずれる。
    """
    sign = math.copysign(1.0, angle)
    theta = math.radians(angle)
    sin, cos = math.sin(theta), math.cos(theta)
    taper = math.atan((root - tip) / (2.0 * length))
    height = settings.sheet_width
    across = height / math.sin(abs(theta))  # シートを斜めに横切る長さ
    narrow, wide = theta - taper * sign, theta + taper * sign

    x0, y0 = start
    x3 = x0 - root * cos / math.tan(narrow) - root * sin
    points = [
        (x0, y0),
        (x0 - height / math.tan(narrow), y0 + height),
        (x3 - height / math.tan(wide), y0 + height),
        (x3, y0),
        (x0, y0),
        (x3, y0),
    ]
    covered = across - root / (2.0 * math.tan(abs(theta)))  # ここまでに覆った長さ
    for j in range(1, pieces):
        covered -= settings.overlap_axial
        if j % 2 == 1:  # シートの上から下へ使う
            width = root - 2.0 * math.tan(taper) * (covered + across)
            first, second = wide, narrow
        else:
            width = root - 2.0 * math.tan(taper) * covered
            first, second = narrow, wide
        x, y = points[-1]
        x3 = (
            x
            - width * cos / 2.0 * (1.0 / math.tan(first) + 1.0 / math.tan(second))
            - width * sin
        )
        points += [
            (x - height / math.tan(first), y + height),
            (x3 - height / math.tan(second), y + height),
            (x3, y),
            (x, y),
            (x3, y),
        ]
        covered += across

    if pieces == 2:
        rest = covered - length
    else:
        rest = length - (covered - across)
    left, right = points[-1], points[-6] if pieces > 1 else points[0]
    middle_x = (left[0] + right[0]) / 2.0 - rest * cos * sign - tip / 2.0 * sin
    middle_y = (left[1] + right[1]) / 2.0 + rest * sin * sign - tip / 2.0 * cos
    points += [
        (middle_x, middle_y),
        (middle_x + tip * sin, middle_y + tip * cos),
        right,
        points[5],
        (points[5][0] + root * sin, points[5][1] + root * cos),
        points[0],
        left,
    ]
    return points


def cut_lines(mandrel, plies, widths, settings):
    """積層角ごとに、切り出し線の折れ線を返す。{角度 [deg]: 形 (点, 2) の座標}"""
    lines = {}
    for i, ply in enumerate(plies):
        placed = lines.setdefault(ply.angle, [])
        start = placed[-1] if placed else (0.0, 0.0)
        root, tip = float(widths.width_root[i]), float(widths.width_tip[i])
        if ply.angle == 0.0:
            points = _straight_ply(
                start, root, tip, mandrel.length, settings.sheet_width, placed
            )
        else:
            pieces = ply.pieces_along or axial_pieces(
                ply.angle, mandrel.length, settings.sheet_width
            )
            points = _angled_ply(
                start, ply.angle, root, tip, mandrel.length, pieces, settings
            )
        # 折れ線を1本につなぐので、前の層の最後の点から書き直す
        placed[-1:] = points
    return {angle: np.array(points) for angle, points in lines.items()}


def write_cut_sheets(lines, folder):
    """PrepregCutSheet_45deg.txt などを folder に書き出し、パスを返す。"""
    paths = []
    for angle, points in lines.items():
        path = folder / f"PrepregCutSheet_{angle:.0f}deg.txt"
        np.savetxt(path, points, delimiter="\t", fmt="%.3f")
        paths.append(path)
    return paths
