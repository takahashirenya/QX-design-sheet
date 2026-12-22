"""楕円パイプの断面性能（VBA「断面係数計算」の Section_Modulus の移植）。"""

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class TubeSection:
    ix: float  # 断面二次モーメント（長軸方向の距離で積分）[mm^4]
    iy: float  # 断面二次モーメント（短軸方向の距離で積分）[mm^4]
    torsion_constant: float  # ねじれ定数 J [mm^4]
    area: float  # 断面積 [mm^2]
    enclosed_area: float  # 板厚中心線が囲む面積 [mm^2]
    perimeter: float  # 板厚中心線の周長 [mm]


@lru_cache(maxsize=1024)  # 桁には同じ断面が続くので、使い回す
def ellipse_tube(b_out, a_out, b_in, a_in, divisions=32766):
    """長半軸 b・短半軸 a [mm] の楕円パイプ。divisions は1/4周の分割数。

    Excelと同じ値にするため、両端 θ=0, π/2 を含む divisions+1 点を足す。
    θ=0 の点だけは、VBAと同じく ∫ds/t への寄与が負になる。
    """
    dtheta = (math.pi / 2.0) / divisions
    theta = dtheta * np.arange(divisions + 1)
    cos, sin = np.cos(theta), np.sin(theta)
    a = (a_in + a_out) / 2.0
    b = (b_in + b_out) / 2.0
    x, y = a * cos, b * sin
    r = np.hypot(x, y)
    dr = np.hypot(a_out * cos, b_out * sin) - np.hypot(a_in * cos, b_in * sin)

    phi = np.full_like(theta, math.pi / 2.0)
    phi[1:] = np.arctan(-((b / a) ** 2) * (x[1:] / y[1:]))
    skew = np.cos(theta - math.pi / 2.0 - phi)
    ds = r * dtheta
    ds[1:] /= skew[1:]
    da = r * dtheta * dr
    thickness = dr * skew

    enclosed = math.pi * a * b
    return TubeSection(
        ix=4.0 * float(np.sum(y * y * da)),
        iy=4.0 * float(np.sum(x * x * da)),
        torsion_constant=4.0 * enclosed**2 / (4.0 * float(np.sum(ds / thickness))),
        area=4.0 * float(np.sum(da)),
        enclosed_area=enclosed,
        perimeter=4.0 * float(np.sum(ds)),
    )
