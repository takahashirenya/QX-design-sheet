"""積層板の剛性と最大応力説による強度（積層構成シートと VBA「強度計算」の移植）。

座標系: x がパイプの軸方向、積層角は x 軸から測る [deg]、z は板厚方向。
応力・弾性率は [GPa]、合応力は [N/m]。
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PlyMaterial:
    """プリプレグ1枚の物性。強度は [GPa]、圧縮強度は負の値で持つ。"""

    e_l: float  # 繊維方向の圧縮ヤング率 [GPa]
    e_t: float  # 直交方向の圧縮ヤング率 [GPa]
    g_lt: float  # せん断弾性率 [GPa]
    nu_l: float  # 圧縮のポアソン比 νL
    nu_t: float  # 圧縮のポアソン比 νT
    strength_l_tension: float
    strength_l_compression: float
    strength_t_tension: float
    strength_t_compression: float
    strength_shear: float
    thickness: float  # 1枚の厚さ [m]


@dataclass(frozen=True)
class LaminateStiffness:
    q: tuple  # (Q11, Q12, Q22, Q66) [GPa]
    q_bar: np.ndarray  # 層ごとの剛性行列 [GPa]、形は (層数, 3, 3)
    z_mid: np.ndarray  # 層中心の板厚方向位置 [m]
    a: tuple  # (A11, A12, A22, A16, A26, A66) [N/m]
    b: tuple  # 同じ並びのカップリング係数 [N]
    d: tuple  # 同じ並びの面外剛性 [N・m]
    abd: np.ndarray  # 6×6の剛性行列
    thickness: float  # 全体の厚さ [m]
    ex: float  # 軸方向の相当弾性係数 [GPa]
    gxy: float  # 相当せん断弾性係数 [GPa]


def _q_bar(q11, q12, q22, q66, theta):
    c, s = math.cos(theta), math.sin(theta)
    c2s2 = c**2 * s**2
    c4s4 = c**4 + s**4
    k1 = q11 - q12 - 2.0 * q66
    k2 = q22 - q12 - 2.0 * q66
    b11 = q11 * c**4 + 2.0 * (q12 + 2.0 * q66) * c2s2 + q22 * s**4
    b22 = q11 * s**4 + 2.0 * (q12 + 2.0 * q66) * c2s2 + q22 * c**4
    b12 = q12 * c4s4 + (q11 + q22 - 4.0 * q66) * c2s2
    b16 = k1 * c**3 * s - k2 * c * s**3
    b26 = k1 * s**3 * c - k2 * s * c**3
    b66 = (q11 + q22 - 2.0 * q12 - 2.0 * q66) * c2s2 + q66 * c4s4
    return np.array([[b11, b12, b16], [b12, b22, b26], [b16, b26, b66]])


def _symmetric(terms):
    t11, t12, t22, t16, t26, t66 = terms
    return np.array([[t11, t12, t16], [t12, t22, t26], [t16, t26, t66]])


def laminate_stiffness(material, angles, counted=None):
    """積層角 [deg]（内側から）を与えて剛性を求める。

    counted を与えると、内側から counted 枚だけを剛性に数える。厚さは全部の枚数で決まる。

    Excelの結果を再現するため、次の2点は一般的な古典積層理論と違うまま残した。
    - Q12 = νT・EL・(1 − νL・νT)。通常は (1 − νL・νT) で割る。
    - A16 の位置に A26 を使う。相当弾性係数の行列では、その一部を板厚で割らない。
    """
    poisson = 1.0 - material.nu_l * material.nu_t
    q11 = material.e_l / poisson
    q12 = material.nu_t * material.e_l * poisson
    q22 = material.e_t / poisson
    q66 = material.g_lt
    q_bar = np.array([_q_bar(q11, q12, q22, q66, math.radians(v)) for v in angles])
    if counted is not None:
        q_bar[counted:] = 0.0

    n = len(angles)
    z = material.thickness * (np.arange(n + 1) - n / 2.0)
    index = ([0, 0, 1, 0, 1, 2], [0, 1, 1, 2, 2, 2])  # 11, 12, 22, 16, 26, 66

    def integrate(power):
        weight = np.diff(z**power) / power * 1e9
        return tuple(np.tensordot(weight, q_bar, axes=1)[index].tolist())

    a, b, d = integrate(1), integrate(2), integrate(3)
    a11, a12, a22, _, a26, a66 = a
    abd = np.block(
        [
            [_symmetric((a11, a12, a22, a26, a26, a66)), _symmetric(b)],
            [_symmetric(b), _symmetric(d)],
        ]
    )

    t = n * material.thickness
    effective = np.array(
        [
            [a11 / t, a12 / t, a26],
            [a12 / t, a22 / t, a26],
            [a26 / t, a26, a66 / t],
        ]
    )
    compliance = np.linalg.inv(effective)
    return LaminateStiffness(
        q=(q11, q12, q22, q66),
        q_bar=q_bar,
        z_mid=(z[:-1] + z[1:]) / 2.0,
        a=a,
        b=b,
        d=d,
        abd=abd,
        thickness=t,
        ex=1e-9 / compliance[0, 0],
        gxy=1e-9 / compliance[2, 2],
    )


def ply_stress(material_axes_angles, stiffness, strain, z=None):
    """層ごとの (σL, σT, τLT) [GPa]。

    material_axes_angles: 積層角 [rad]、strain: [ε0, κ] の6成分、
    z: 応力を求める板厚方向の位置 [m]。省略すると層の中心。
    """
    z = stiffness.z_mid if z is None else z
    layer_strain = strain[:3] + z[:, None] * strain[3:]
    sx, sy, sxy = np.einsum("kij,kj->ki", stiffness.q_bar, layer_strain).T
    c, s = np.cos(2.0 * material_axes_angles), np.sin(2.0 * material_axes_angles)
    mean, half = (sx + sy) / 2.0, (sx - sy) / 2.0
    return mean + half * c + sxy * s, mean - half * c - sxy * s, -half * s + sxy * c


def compressive_strength(material, angles, digits):
    """軸方向の圧縮で、どの層も壊れない最大の合応力 Nx [N/m]（負の値）を求める。

    −10^6 N/m 刻みで荷重を増やし、壊れたら1つ戻して刻みを1/10にする。
    これを digits+1 回繰り返す（VBA「強度計算」と同じ手順で、反復は最大1001回）。
    """
    stiffness = laminate_stiffness(material, angles)
    unit_strain = np.linalg.inv(stiffness.abd)[:, 0]
    theta = np.radians(np.asarray(angles, dtype=float))
    load, step, refinements = 0.0, -1.0e6, 0
    for _ in range(1001):
        load += step
        s_l, s_t, s_lt = ply_stress(theta, stiffness, unit_strain * load)
        safe = (
            (material.strength_l_compression < s_l)
            & (s_l < material.strength_l_tension)
            & (material.strength_t_compression < s_t)
            & (s_t < material.strength_t_tension)
            & (np.abs(s_lt) < material.strength_shear)
        )
        if not safe.all():
            load -= step
            step *= 0.1
            refinements += 1
        if refinements > digits:
            break
    return load
