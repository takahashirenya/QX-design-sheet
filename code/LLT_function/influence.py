"""循環から垂直誘導速度を求める影響係数 Qij（VBA の ypzp, Rij, Qij をまとめたもの）。"""

import numpy as np

_RAD = np.pi / 180.0


def influence_matrix(y_cp, z_cp, dihedral_angle, half_width, height):
    """全パネル間の Qij [1/m]。地面に対する鏡像の寄与を含む。

    y_cp, z_cp: コントロールポイント [m]、dihedral_angle: 上反角 [deg]（左翼は負）、
    half_width: パネル半幅 [m]、height: 翼中心の高度 [m]。
    """
    angle = _RAD * dihedral_angle
    cos, sin = np.cos(angle), np.sin(angle)
    dy = y_cp[:, None] - y_cp
    dz = z_cp[:, None] - z_cp
    dz_mirror = z_cp[:, None] + z_cp + 2.0 * height

    def pair(across, up):
        """渦の両端からの寄与の、横方向と上下方向の成分。"""
        plus, minus = across - half_width, across + half_width
        up_squared = up * up
        inverse_plus = 1.0 / (plus * plus + up_squared)
        inverse_minus = 1.0 / (minus * minus + up_squared)
        return (
            minus * inverse_minus - plus * inverse_plus,
            up * (inverse_minus - inverse_plus),
        )

    direct_y, direct_z = pair(dy * cos + dz * sin, dz * cos - dy * sin)
    mirror_y, mirror_z = pair(dy * cos - dz_mirror * sin, dy * sin + dz_mirror * cos)
    # 角度の和と差の三角関数は、加法定理で1枚ごとの値から作る
    cos_cos, sin_sin = np.outer(cos, cos), np.outer(sin, sin)
    sin_cos, cos_sin = np.outer(sin, cos), np.outer(cos, sin)
    return (
        direct_y * (cos_cos + sin_sin)
        + direct_z * (sin_cos - cos_sin)
        - mirror_y * (cos_cos - sin_sin)
        - mirror_z * (sin_cos + cos_sin)
    )
