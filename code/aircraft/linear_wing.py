"""主翼の線形LLT（VBA「線形VLM_wing」の移植）。

断面揚力傾斜を一定とみなした連立方程式から循環を直接求める。変形（たわみ・ねじれ）を
更新しながら3回だけ解くので、LLT.vlm_wing の反復計算より速い。ポーラー解析など、
条件を変えて何度も解く計算に使う。

座標系: x 前方、y 右翼側、z 上方が正。左翼端から右翼端の順にパネルを並べる。
角度は [deg]、長さは [m]、力は [N]。引数は LLT.vlm_wing と同じ形の辞書。
"""

import math

import numpy as np

from LLT_function.calculate_specifications import calculate_specifications

_RAD = math.pi / 180.0
_DEG = 180.0 / math.pi

ITERATIONS = 3
ALPHA_RANGE = (-10.0, 20.0)  # 有効迎角の制限 [deg]
REYNOLDS_RANGE = (1.0e5, 1.0e6)


def _outward(values, n):
    """翼中心から翼端へ累積する。values はパネルごと、戻り値はリブ位置ごと。"""
    left = np.concatenate([np.cumsum(values[:n][::-1])[::-1], [0.0]])
    return np.concatenate([left, np.cumsum(values[n:])])


def _influence(y, z, dihedral, half_width, height):
    """循環から垂直誘導速度を求める影響係数 Qij（地面に対する鏡像を含む）。"""
    angle = _RAD * dihedral
    cos, sin = np.cos(angle), np.sin(angle)
    dy = y[:, None] - y
    dz = z[:, None] - z
    dz_mirror = z[:, None] + z + 2.0 * height
    yp, zp = dy * cos + dz * sin, -dy * sin + dz * cos
    ym, zm = dy * cos - dz_mirror * sin, dy * sin + dz_mirror * cos

    def pair(across, up):
        plus, minus = across - half_width, across + half_width
        r_plus, r_minus = plus**2 + up**2, minus**2 + up**2
        return minus / r_minus - plus / r_plus, up / r_minus - up / r_plus

    direct_y, direct_z = pair(yp, zp)
    mirror_y, mirror_z = pair(ym, zm)
    difference = angle[:, None] - angle
    total = angle[:, None] + angle
    return (
        direct_y * np.cos(difference)
        + direct_z * np.sin(difference)
        - mirror_y * np.cos(total)
        - mirror_z * np.sin(total)
    )


def _root_moments(force_n, force_t, moment_spar, weight, dihedral, y, z, y_cp, z_cp, n):
    """リブ位置の曲げモーメントとトルク [N・m]。翼端から内側へ足す。"""
    angle = _RAD * dihedral
    vertical = force_n * np.cos(angle) - weight
    lateral = force_n * np.sin(np.abs(angle))
    # outside[i, j]: パネル j がリブ i より外側にあるか
    station = np.arange(2 * n + 1)[:, None]
    panel = np.arange(2 * n)
    outside_left = (station <= n) & (panel < station)
    outside_right = (station >= n) & (panel >= station)
    outside = outside_left.astype(float) + outside_right
    outside[n] *= 0.5  # 翼根は左右の両方から足されるので平均にする
    arm_y = np.abs(y_cp - y[:, None])
    arm_z = z_cp - z[:, None]
    bending = np.sum(outside * (vertical * arm_y + lateral * np.abs(arm_z)), axis=1)
    torque = np.sum(outside * (moment_spar + force_t * arm_z), axis=1)
    return bending, torque


def solve_linear_wing(wing, state, data):
    """線形LLTを解き、LLT の Specifications と同じ名前の値を持つ辞書を返す。

    循環・有効迎角などパネルごとの配列も circulation, alpha_effective などの名前で入る。
    引数の辞書は書き換えない。
    """
    n = int(wing["span_div"])
    dy = np.broadcast_to(np.asarray(wing["dy"], dtype=float), (2 * n,))
    chord = data["chord_cp"]
    mixture = data["foil_mixture"]
    airspeed = state["Vair"]
    # 翼型の多項式をパネルごとに混ぜたもの。形は (15, 2n)
    cl_c, cdp_c, cm_c = (
        data[name] @ mixture.T for name in ("Cl_coef", "Cdp_coef", "Cm_coef")
    )
    side = np.repeat([-1.0, 1.0], n)  # 左翼で −1、右翼で +1
    slope = cl_c[1]  # 断面揚力傾斜 [1/deg]
    theta = np.zeros(2 * n + 1)  # たわみ角 [deg]
    phi = np.zeros(2 * n + 1)  # ねじれ角 [deg]

    def section(alpha, reynolds):
        terms = np.stack(
            [alpha**k for k in range(9)] + [reynolds**k for k in range(1, 7)]
        )
        return tuple(np.sum(c * terms, axis=0) for c in (cl_c, cdp_c, cm_c))

    for _ in range(ITERATIONS):
        setting = data["setting_angle0"] + (phi[:-1] + phi[1:]) / 2.0
        flex = (theta[:-1] + theta[1:]) / 2.0
        dihedral = data["dihedral_angle0"] + side * flex  # 左翼の上反角は負
        angle = _RAD * dihedral
        y = _outward(dy * np.cos(angle), n)
        y[:n] *= -1.0
        z = _outward(dy * np.sin(angle) * side, n)
        y_cp = (y[:-1] + y[1:]) / 2.0
        z_cp = (z[:-1] + z[1:]) / 2.0
        influence = _influence(y_cp, z_cp, dihedral, dy / 2.0, state["hE"])

        local_speed = airspeed - _RAD * state["r"] * y_cp
        reynolds = np.clip(local_speed * chord / state["mu"], *REYNOLDS_RANGE)
        geometric_alpha = (
            state["alpha"]
            + setting
            + _DEG * np.arctan(_RAD * state["p"] * y_cp / local_speed)
            + _DEG
            * np.arctan(
                airspeed * math.sin(_RAD * state["beta"]) * np.sin(angle) / local_speed
            )
        )

        cl, _, _ = section(np.clip(geometric_alpha, *ALPHA_RANGE), reynolds)
        matrix = influence + np.diag(8.0 * math.pi / (chord * slope))
        solved = np.linalg.solve(matrix, 4.0 * math.pi * local_speed * cl / slope)
        downwash = influence @ solved / (4.0 * math.pi)
        alpha_induced = _DEG * np.arctan(downwash / local_speed)
        alpha = np.clip(geometric_alpha - alpha_induced, *ALPHA_RANGE)
        cl, cdp, cm = section(alpha, reynolds)

        circulation = 0.5 * chord * local_speed * cl
        force = state["rho"] * circulation * dy
        lift = float(np.sum(force * local_speed * np.cos(angle)))
        drag_induced = float(np.sum(force * downwash))

        q_area = 0.5 * state["rho"] * local_speed**2 * chord * dy * np.cos(angle)
        tilt = _RAD * (alpha - setting)
        force_n = q_area * (cl * np.cos(tilt) - cdp * np.sin(tilt))
        force_t = q_area * (-cl * np.sin(tilt) + cdp * np.cos(tilt))
        cm_spar = cm + cl * (wing["hspar"] - wing["hac"])
        bending, torque = _root_moments(
            force_n,
            force_t,
            q_area * chord * cm_spar,
            data["dw"],
            dihedral,
            y,
            z,
            y_cp,
            z_cp,
            n,
        )
        # パネルごとの曲げとねじりには、翼端側のリブの値を使う
        outer = np.concatenate([np.arange(n), np.arange(n + 1, 2 * n + 1)])
        theta = _DEG * _outward(bending[outer] / data["Eix"] * dy, n)
        phi = _DEG * _outward(torque[outer] / data["GJ"] * dy, n)

    result = {
        "span_div": n,
        "dy": dy,
        "hspar": wing["hspar"],
        "hac": wing["hac"],
        "dynamic_pressure": 0.5 * state["rho"] * airspeed**2,
    }
    calculate_specifications(
        result,
        state,
        1,
        dihedral,
        chord,
        y,
        np.vstack([y_cp, z_cp]),
        slope,
        q_area * cdp,
        force_n,
        force_t,
        q_area * chord * cm,
        cl,
        cdp,
        np.array([lift]),
        np.array([drag_induced]),
    )
    # VBAのまま、パネル数 − 1 で割った平均
    result["epsilon"] = float(np.sum(alpha_induced)) / (2 * n - 1)
    result.update(
        circulation=circulation,
        alpha_effective=alpha,
        alpha_induced=alpha_induced,
        reynolds=reynolds,
        y=y,
        z=z,
        theta=theta,
        phi=phi,
        bending_moment=bending,
        torque=torque,
    )
    return result

