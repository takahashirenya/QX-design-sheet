import numpy as np


def calculation_cp(Wing, state, cp, y, z):

    n = int(Wing["span_div"])

    # 軽い形状チェック（必要なら外してOK）
    if cp.shape != (3, 2 * n):
        raise ValueError(f"cp shape must be (3, {2*n}), got {cp.shape}")
    if y.shape[0] != 2 * n + 1 or z.shape[0] != 2 * n + 1:
        raise ValueError(f"y,z length must be {2*n+1}")

    # リブとリブの中点
    cp[0] = 0.0
    cp[1] = 0.5 * (y[:-1] + y[1:])
    cp[2] = 0.5 * (z[:-1] + z[1:])
