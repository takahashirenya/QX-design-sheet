"""翼型の座標から求める寸法と、断面係数の多項式近似。

元のブックのVBA「翼形状計算」「翼型変更」「翼型座標ファイル入力」と、リポジトリのブックの
VBA「翼型幾何計算」の移植。座標はコード長を1とした (x, z) で、後縁から上面を通って前縁へ
行き、下面を通って後縁へ戻る順に並べる。
"""

import math
from dataclasses import dataclass

import numpy as np

from aircraft.tail_surface import AirfoilPolynomial

CAMBER_DEGREE = 8
ALPHA_DEGREE = 8  # 迎角の次数
REYNOLDS_DEGREE = 6  # レイノルズ数の次数（Cl には使わない）


def read_coordinates(path):
    """翼型の座標ファイル（.dat か .txt）を読む。

    1行目の翼型名、空の行、# で始まる行は飛ばす。区切りは空白、タブ、カンマ。
    """
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    points = []
    for i, line in enumerate(lines):
        fields = line.replace(",", " ").split()
        if len(fields) < 2 or fields[0].startswith("#"):
            continue
        try:
            points.append((float(fields[0]), float(fields[1])))
        except ValueError:
            if i > 0:
                raise
    if not points:
        raise ValueError(f"{path.name} に座標がありません")
    return np.array(points)


def resample(points, count=100):
    """座標点の数と x の並びをそろえる。違う翼型を同じ番号の点どうしで混ぜるのに使う。

    上面と下面を count 個ずつの区間に分け、前縁と後縁に近いほど細かくする。
    戻り値の点の数は 2・count + 1。
    """
    points = np.asarray(points, dtype=float)
    leading = int(np.argmin(points[:, 0]))
    upper, lower = points[: leading + 1][::-1], points[leading:]
    x = (1.0 - np.cos(np.pi * np.arange(count + 1) / count)) / 2.0
    x = upper[0, 0] + (1.0 - upper[0, 0]) * x
    top = np.interp(x, upper[:, 0], upper[:, 1])
    bottom = np.interp(x, lower[:, 0], lower[:, 1])
    return np.concatenate(
        [np.column_stack([x, top])[::-1], np.column_stack([x, bottom])[1:]]
    )


@dataclass(frozen=True)
class AirfoilShape:
    """コード長を1としたときの寸法。"""

    camber_x: np.ndarray  # キャンバーラインの x（上面の座標点と同じ、後縁から前縁の順）
    camber_z: np.ndarray
    perimeter: float  # 全周
    plank_length: float  # プランクを張る部分の長さ
    cap_length: float  # プランクのない部分の長さ（リブ材長）
    area: float  # リブ面積
    thickness: float  # 桁位置の翼厚 [%]


def _lower_surface_height(x, z, position, upper_count):
    """下面の、x = position での高さ。すぐ後ろの座標点と、その1つ前の点で直線補間する。"""
    last = len(x) - 1
    behind = x[last : upper_count - 1 : -1] - position
    ahead = np.flatnonzero(behind < 0.0)
    if len(ahead):
        behind = behind[: ahead[0]]
    if len(behind) == 0:
        return z[last]
    k = last - int(np.argmin(behind))
    if k == 0 or x[k] == x[k - 1]:
        return z[k]
    slope = (z[k] - z[k - 1]) / (x[k] - x[k - 1])
    return z[k - 1] + slope * (position - x[k - 1])


def airfoil_shape(points, plank_upper, plank_lower, spar_position):
    """翼型の寸法を求める。plank_upper と plank_lower は、プランクの後端の x/c。

    翼厚は桁位置そのものではなく、桁位置のすぐ後ろの座標点での値（VBAと同じ）。

    元のブックのVBAは、下面のプランクが上面より後ろまである場合に、上面の一部も下面分
    として数えてしまう。リポジトリのブックで直されているので、そちらに合わせた。
    """
    x, z = np.asarray(points, dtype=float).T
    upper = int(np.sum(np.diff(x) < 0.0))  # 上面の区間の数
    lower_z = np.array(
        [_lower_surface_height(x, z, xi, upper) for xi in x[: upper + 1]]
    )
    behind_spar = np.flatnonzero(x[: upper + 1] > spar_position)
    thickness = 0.0
    if len(behind_spar):
        i = behind_spar[-1]
        thickness = z[i] - lower_z[i]

    step = np.hypot(np.diff(x), np.diff(z))
    limit = np.where(np.arange(len(step)) < upper, plank_upper, plank_lower)
    perimeter = float(step.sum())
    plank = float(step[x[:-1] < limit].sum())

    # 上面の i 番と下面の i 番を結ぶ線で、細い台形に分ける
    pairs = (len(x) - 2) // 2
    depth = z[: pairs + 1] - z[::-1][: pairs + 1]
    area = float(np.sum((depth[1:] + depth[:-1]) / 2.0 * np.abs(np.diff(x[: pairs + 1]))))
    return AirfoilShape(
        camber_x=x[: upper + 1],
        camber_z=(z[: upper + 1] + lower_z) / 2.0,
        perimeter=perimeter,
        plank_length=plank,
        cap_length=perimeter - plank,
        area=area,
        thickness=100.0 * float(thickness),
    )


def fit_camber(shape):
    """キャンバーラインを x/c の8次式で近似し、0次からの係数を返す。"""
    return _least_squares(_powers(shape.camber_x, 0, CAMBER_DEGREE), shape.camber_z)


def _powers(values, first, last):
    return np.stack([values**k for k in range(first, last + 1)], axis=1)


def _least_squares(matrix, target):
    """最小二乗法の係数。

    VBAは正規方程式の逆行列をそのまま計算する。レイノルズ数の6乗まで含む式では桁落ちが
    大きいので、列の大きさをそろえてから解く。求める式は同じ。
    """
    scale = np.linalg.norm(matrix, axis=0)
    scale[scale == 0.0] = 1.0
    solution, *_ = np.linalg.lstsq(matrix / scale, target, rcond=None)
    return solution / scale


# ---------------------------------------------------------------- 断面係数


def polar_file(folder, foil, reynolds, ncrit=9.0):
    """XFLR5が書き出す解析結果のファイル名（マッハ0、Type 1）。"""
    return folder / f"{foil}_T1_Re{reynolds / 1e6:.3f}_M0.00_N{ncrit:.1f}.txt"


def read_polar(path, alpha_range=(-math.inf, math.inf)):
    """XFLR5の解析結果を読む。列は (迎角 [deg], Cl, Cd, Cm)。"""
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[11:]:
        fields = line.split()
        if not fields:
            continue
        values = [float(fields[i]) for i in (0, 1, 2, 4)]
        if alpha_range[0] <= values[0] <= alpha_range[1]:
            rows.append(values)
    return np.array(rows).reshape(-1, 4)


def load_polars(folder, foil, reynolds_range, alpha_range, ncrit=9.0):
    """{レイノルズ数: read_polar の結果} を返す。範囲は (最小, 最大, 刻み)。"""
    first, last, step = reynolds_range
    polars = {}
    for i in range(round((last - first) / step) + 1):
        reynolds = first + step * i
        path = polar_file(folder, foil, reynolds, ncrit)
        polars[reynolds] = read_polar(path, alpha_range)
    return polars


def fit_polars(polars):
    """断面係数を、迎角の8次式とレイノルズ数の6次式の和で近似する。

    polars: {レイノルズ数: read_polar の結果}
    Cl はレイノルズ数の項を使わない。
    """
    data = np.concatenate([rows for rows in polars.values()])
    reynolds = np.concatenate([np.full(len(rows), re) for re, rows in polars.items()])
    alpha = _powers(data[:, 0], 0, ALPHA_DEGREE)
    both = np.hstack([alpha, _powers(reynolds, 1, REYNOLDS_DEGREE)])
    cl = np.zeros(both.shape[1])
    cl[: alpha.shape[1]] = _least_squares(alpha, data[:, 1])
    return AirfoilPolynomial(
        cl=cl,
        cdp=_least_squares(both, data[:, 2]),
        cm=_least_squares(both, data[:, 3]),
    )
