"""カウルのフレーム形状（カウルシートと VBA「フレーム計算」の移植）。

側面から見た翼型と上から見た翼型をつなぎ、機体前後方向に並ぶ断面（フレーム）を作る。
座標系: x 前方、y 右翼側、z 上方が正 [m]。フレームは後縁側から前縁側の順に並べ、
1枚は正面から見て一番上の点から、右側を通って一番下の点までの半周分とする。
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CowlSpec:
    side: np.ndarray  # 側面翼型の (x/c, z/c)。上面の後縁→前縁→下面の後縁の順
    top: np.ndarray  # 上面翼型の (x/c, y/c)。順序は同じ
    chord: float  # 全長 [m]
    offset: tuple  # 前縁の位置 (x, y, z) [m]
    incidence: float  # 取り付け角 [deg]。頭上げが正
    frame_count: int  # 希望するフレーム数。実際の数は座標点の間隔で決まる
    divisions: int  # 1/4周の分割数


@dataclass(frozen=True)
class CowlFrames:
    frames: np.ndarray  # 形は (フレーム, 周方向の点, xyz) [m]
    side: np.ndarray  # 大きさと取り付け角を反映した側面翼型 [m]、形は (点, xyz)
    top: np.ndarray
    max_area: float  # 最大断面積 [m^2]
    volume: float  # [m^3]
    wetted_area: float  # [m^2]

    @property
    def frame_count(self):
        """0番（後縁）を除いたフレームの数。シートの「フレーム数」と同じ。"""
        return len(self.frames) - 1


def _place(points, axis, chord, incidence):
    """翼型を実寸にして取り付け角だけ回し、前縁を原点に移す。

    axis は、翼型の厚さ方向が y (1) か z (2) か。戻り値は (座標, 前縁の番号)。
    """
    xyz = np.zeros((len(points), 3))
    xyz[:, 0] = points[:, 0] * chord
    xyz[:, axis] = points[:, 1] * chord
    leading = int(np.sum(np.diff(xyz[:, 0]) < 0.0))
    angle = math.radians(incidence)
    cos, sin = math.cos(angle), math.sin(angle)
    x, z = xyz[:, 0].copy(), xyz[:, 2].copy()
    xyz[:, 0] = x * cos + z * sin
    xyz[:, 2] = -x * sin + z * cos
    return xyz - xyz[leading], leading


def cowl_frames(spec):
    """フレームの座標と、断面積・体積・濡れ面積を求める。

    Excelの結果に合わせて残した点
    - 断面積と周長を y-z ではなく x-y の座標から計算している。1枚のフレームは x が
      一定なので、断面積は「x 座標×最大幅」、周長は「幅」になる。このため、
      最大断面積・体積・濡れ面積は実際の値ではなく、前縁位置を変えると値も変わる。
    - 下面の座標を探すとき、後ろから数えた番号を前から数えた番号として使っている。
      上下対称な側面翼型なら影響はない。
    """
    side, side_leading = _place(spec.side, 2, spec.chord, spec.incidence)
    top, top_leading = _place(spec.top, 1, spec.chord, spec.incidence)
    interval = side_leading // (spec.frame_count - 1)
    count = side_leading // interval
    m = spec.divisions
    blend = np.arange(m + 1) / m
    angle = math.pi / 2.0 * blend
    cos, sin = np.cos(angle), np.sin(angle)
    side_down = len(side) - side_leading + 1

    def last_ahead(values, x):
        """並びの中で、値が x より大きい最後の番号。なければ0。"""
        ahead = np.flatnonzero(values > x)
        return int(ahead[-1]) if len(ahead) else 0

    frames = np.zeros((count + 1, 2 * m + 1, 3))
    for i, frame in enumerate(frames):
        station = i * interval
        x = side[station, 0]
        near_top = last_ahead(top[: top_leading + 1, 0], x)
        near_side = last_ahead(side[::-1, 0][: side_down + 1], x)
        width, centre = top[near_top, 1], top[near_top, 2]
        # 上面側: 側面翼型の高さから上面翼型の幅へ、周方向に少しずつ変える
        radius = (side[station, 2] - centre) * (1.0 - blend) + width * blend
        frame[:, 0] = x
        frame[: m + 1, 1] = radius * sin
        frame[: m + 1, 2] = centre + radius * cos
        # 下面側
        depth = abs(side[near_side, 2] - centre)
        radius = depth * blend + abs(width) * (1.0 - blend)
        frame[m:, 1] = radius * cos
        frame[m:, 2] = centre - radius * sin
    frames[0, 1:] = frames[0, 0]  # 後縁は1点にそろえる
    frames += np.asarray(spec.offset, dtype=float)

    x, y = frames[..., 0], frames[..., 1]
    cross = x[:, :-1] * y[:, 1:] - x[:, 1:] * y[:, :-1]
    area = np.abs(cross).sum(axis=1)  # 左右両側
    length = 2.0 * np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)).sum(axis=1)
    dx = np.abs(np.diff(x[:, 0]))
    return CowlFrames(
        frames=frames,
        side=side,
        top=top,
        max_area=float(area[1:].max()),
        volume=float(np.sum((area[1:] + area[:-1]) / 2.0 * dx)),
        wetted_area=float(np.sum((length[1:] + length[:-1]) / 2.0 * dx)),
    )


def fusion_frames(result):
    """Fusion 360 で読むための、1周分のフレーム座標を返す。

    単位は [cm]。形は (フレーム, 周方向の点, xyz)。一番高いフレームより後縁側は、
    上端の高さがそろうように持ち上げる（VBAと同じ）。
    """
    half = result.frames * 100.0
    mirrored = half[:, -2::-1] * np.array([1.0, -1.0, 1.0])
    loops = np.concatenate([half, mirrored], axis=1)
    top = loops[:, 0, 2]
    highest = int(np.argmax(top))
    loops[: highest + 1, :, 2] += (top[highest] - top[: highest + 1])[:, None]
    return loops


def write_fusion_frames(result, folder):
    """フレームごとに Frame0.csv, Frame1.csv, … を folder に書き出し、パスを返す。"""
    paths = []
    for i, loop in enumerate(fusion_frames(result)):
        path = folder / f"Frame{i}.csv"
        np.savetxt(path, loop, delimiter=",", fmt="%.10g")
        paths.append(path)
    return paths
