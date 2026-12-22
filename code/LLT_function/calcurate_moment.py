import numpy as np
from dataclasses import dataclass


@dataclass
class Specifications:
    span_div: int  # = n


@dataclass
class Variables:
    # 必要ならここに状態量を追加（VBAでも使っていないのでダミー）
    pass


def calculation_moment(
    Wing: Specifications,
    state: Variables,
    dN: np.ndarray,  # shape: (2*n,)
    dT: np.ndarray,  # shape: (2*n,)
    dM_cg: np.ndarray,  # shape: (2*n,)
    dW: np.ndarray,  # shape: (2*n,)
    dihedral_angle: np.ndarray,  # shape: (2*n,) [deg または rad*angle を下の rad で処理]
    cp: np.ndarray,  # shape: (2, 2*n)  cp[0,:]=y座標, cp[1,:]=z座標
    y: np.ndarray,  # shape: (2*n+1,)
    z: np.ndarray,  # shape: (2*n+1,)
    rad: float = np.pi
    / 180.0,  # 角度が度のときは既定値のまま、既にラジアンなら 1.0 を渡す
):
    """
    VBAの Sub calculation_Moment(...) と同じ結果を、行列の和で求める。
    返り値は全て shape=(2*n+1) で、リブ位置の値。両翼端はゼロ、翼根（中央）は
    左右から求めた値の平均。
    """
    n = Wing["span_div"]
    node = np.arange(2 * n + 1)[:, None]
    panel = np.arange(2 * n)
    # outside[i, j]: リブ i より翼端側にパネル j があれば 1
    left = (node <= n) & (panel < node)
    right = (node >= n) & (panel >= node)
    outside = left.astype(float) + right
    outside[n] *= 0.5

    angle = rad * dihedral_angle
    vertical = dN * np.cos(angle) - dW
    lateral = dN * np.sin(np.abs(angle))
    arm_y = outside * np.abs(cp[0] - y[:, None])
    offset_z = outside * (cp[1] - z[:, None])

    Bending_Moment = arm_y @ vertical + np.abs(offset_z) @ lateral
    Bending_Moment_T = arm_y @ dT  # ヨー方向の曲げ
    Shear_Force = outside @ vertical
    Torque = outside @ dM_cg + offset_z @ dT
    return Bending_Moment, Bending_Moment_T, Shear_Force, Torque
