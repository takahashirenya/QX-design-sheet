import numpy as np


def calculation_yz(
    Wing,
    state,
    setting_angle0,
    setting_angle,
    phi,
    dihedral_angle0,
    dihedral_angle,
    theta,
    y,
    z,
    y_center=0.0,
    z_center=0.0,
):
    n = Wing["span_div"]
    rad = np.pi / 180.0
    dy = np.broadcast_to(np.asarray(Wing["dy"], dtype=float), (2 * n,))
    side = np.repeat([-1.0, 1.0], n)

    # 角度は[deg]のまま。左翼の上反角は負なので、たわみ角は引く
    setting_angle[:] = setting_angle0 + 0.5 * (phi[:-1] + phi[1:])
    dihedral_angle[:] = dihedral_angle0 + side * 0.5 * (theta[:-1] + theta[1:])

    # 翼中央から両翼端へ、パネル幅ずつ進む
    step_y = dy * np.cos(rad * dihedral_angle)
    step_z = dy * np.sin(rad * dihedral_angle)
    y[n] = y_center
    z[n] = z_center
    y[n + 1 :] = y_center + np.cumsum(step_y[n:])
    z[n + 1 :] = z_center + np.cumsum(step_z[n:])
    y[:n] = y_center - np.cumsum(step_y[:n][::-1])[::-1]
    z[:n] = z_center - np.cumsum(step_z[:n][::-1])[::-1]

    # VBAのSubに合わせて戻り値は無し（破壊的更新）
    return None
