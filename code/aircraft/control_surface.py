"""対称翼D-BOXのせん断中心・断面性能（VBA「舵面計算」の移植）。"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DBoxSection:
    control_ratio: float  # 舵面サイズ cf/c [-]
    fixed_chord: float  # 安定板のコード長 [m]
    shear_center_ratio: float  # 前縁からのせん断中心位置 [-]（コード長比）
    hinge_to_shear_center: float  # 安定板の後端からせん断中心までの距離 [m]
    ix: float  # 断面二次モーメント [mm^4]
    torsion_constant: float  # ねじれ定数 [mm^4]
    perimeter: float  # 周長 [m]
    area: float  # 断面積 [m^2]
    enclosed_area: float  # 囲む面積 [m^2]


def _naca_half_thickness(x, thickness_percent):
    return (thickness_percent / 20.0) * (
        0.2969 * np.sqrt(x)
        - 0.126 * x
        - 0.3516 * x**2
        + 0.2843 * x**3
        - 0.1015 * x**4
    )


def dbox_section(chord_mm, control_ratio, naca_thickness, skin_mm, nodes=1000):
    """コード長 [mm]、舵面比 cf/c、NACA00XX の XX、外板厚 [mm] から断面性能を求める。

    縦の板は重ねしろがあるため、厚さを外板の2倍とする。
    """
    cut = 1.0 - control_ratio
    # 後縁→上面→前縁→下面→後縁の順の点
    i = np.arange(2 * nodes + 1)
    xs = np.where(i < nodes, 1.0 - (1.0 / nodes) * i, (1.0 / nodes) * (i - nodes))
    ys = _naca_half_thickness(xs, naca_thickness)
    ys = np.where(i < nodes, ys, -ys)
    kept = xs < cut
    skin = np.column_stack([xs[kept], ys[kept]])
    y_top = ys[: nodes][~kept[: nodes]][-1]
    # VBAの整数への代入は四捨五入（偶数丸め）
    web_div = round(abs(float(y_top - skin[-1, 1])) * nodes)
    skin = skin * chord_mm

    n = len(skin) - 1
    web_y = skin[n, 1] + abs(skin[0, 1] - skin[n, 1]) / web_div * np.arange(web_div + 1)
    web = np.column_stack([np.full(web_div + 1, skin[0, 0]), web_y])
    points = np.vstack([skin[:n], web])

    step = np.diff(points, axis=0)
    mid = (points[:-1] + points[1:]) / 2.0
    x, y = mid.T
    is_skin = np.arange(len(mid)) < n
    t = np.where(is_skin, skin_mm, 2.0 * skin_mm)
    phi = np.full(len(mid), math.pi / 2.0)
    phi[:n] = np.arctan(step[:n, 1] / step[:n, 0])
    ds = np.hypot(step[:, 0], step[:, 1])
    da = t * ds
    ds_t = ds / t
    first_moment = np.cumsum(y * t * ds)

    ix = float(np.sum(y * y * da))
    enclosed = float(np.sum(np.abs(y) * np.abs(step[:, 0])))
    q0 = float(np.sum(first_moment * ds_t) / np.sum(ds_t))
    shear_flow = -(first_moment - q0) / ix
    arm = np.hypot(x, y) * np.sin(np.arctan(y / x) - phi)
    e = -float(np.sum(shear_flow * ds * arm)) / chord_mm

    return DBoxSection(
        control_ratio=1.0 - cut,
        fixed_chord=cut * chord_mm * 1e-3,
        shear_center_ratio=e,
        hinge_to_shear_center=(cut - e) * chord_mm * 1e-3,
        ix=ix,
        torsion_constant=4.0 * enclosed**2 / float(np.sum(ds_t)),
        perimeter=float(np.sum(ds)) * 1e-3,
        area=float(np.sum(da)) * 1e-6,
        enclosed_area=enclosed * 1e-6,
    )


def linear_control_ratios(root_ratio, tip_ratio, span_div):
    """舵面比をスパン方向に直線補間する（span_div+1 点）。"""
    i = np.arange(span_div + 1)
    return (root_ratio * (span_div - i) + tip_ratio * i) / span_div
