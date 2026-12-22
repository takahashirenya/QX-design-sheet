# culculate_phi_theta.py
from math import pi
from typing import Sequence, Any
import numpy as np


def calculation_phi_theta(
    wing: Any,  # dict / dataclass いずれも可（span_div, dy を持つ）
    state: Any,  # 未使用（互換のため）
    deflection: np.ndarray,  # 長さ 2n+1
    theta: np.ndarray,  # 長さ 2n+1 （関数内でrad計算→degで上書き）
    phi: np.ndarray,  # 長さ 2n+1 （関数内でrad計算→degで上書き）
    bending_moment: Sequence[float],  # 長さ 2n+1（両翼端はゼロ）
    torque: Sequence[float],  # 長さ 2n+1（両翼端はゼロ）
    eix: Sequence[float],  # 長さ 2n
    gj: Sequence[float],  # 長さ 2n
) -> None:
    # --- 取り出し（dict/dataclass対応） ---
    if isinstance(wing, dict):
        n = int(wing["span_div"])
        dy = wing["dy"]
    else:
        n = int(getattr(wing, "span_div"))
        dy = getattr(wing, "dy")

    nodes = 2 * n + 1
    pans = 2 * n

    widths = np.broadcast_to(np.asarray(dy, dtype=float), (pans,))

    # --- 入力サイズざっくりチェック ---
    for name, arr, exp in [
        ("deflection", deflection, nodes),
        ("theta", theta, nodes),
        ("phi", phi, nodes),
        ("eix", eix, pans),
        ("gj", gj, pans),
    ]:
        if len(arr) != exp:
            raise ValueError(f"{name} length mismatch: expected {exp}, got {len(arr)}")

    # VBA は ReDim(2*n) で 0..2n の配列を作り、翼端値をゼロのまま
    # 使用する。最終パネル値による外挿はしない。
    bm_ext = np.asarray(bending_moment, dtype=float)
    tq_ext = np.asarray(torque, dtype=float)
    if bm_ext.size != nodes or tq_ext.size != nodes:
        raise ValueError(
            f"bending_moment と torque は長さ {nodes}（2n+1）にしてください"
        )

    def ratio(numerator, denominator):
        """割り算。0・NaN・Inf があるパネルの寄与は0にする。"""
        denominator = np.asarray(denominator, dtype=float)
        usable = (
            np.isfinite(numerator) & np.isfinite(denominator) & (denominator != 0.0)
        )
        return np.divide(
            numerator, denominator, out=np.zeros(pans), where=usable
        )

    def outward(steps):
        """パネルごとの増分を、翼根から両翼端へ足す。"""
        left = np.cumsum(steps[:n][::-1])[::-1]
        return np.concatenate([left, [0.0], np.cumsum(steps[n:])])

    # パネルの曲げモーメントとトルクには、翼端側のリブの値を使う
    outer = np.concatenate([np.arange(n), np.arange(n + 1, nodes)])
    inner = np.concatenate([np.arange(1, n + 1), np.arange(n, 2 * n)])
    theta[:] = outward(ratio(bm_ext[outer], eix) * widths)  # [rad]
    deflection[:] = outward(theta[inner] * widths)  # [m]
    phi[:] = outward(ratio(tq_ext[outer] * widths, gj))  # [rad]

    # --- [rad]→[deg] ---
    theta *= 180.0 / pi
    phi *= 180.0 / pi
