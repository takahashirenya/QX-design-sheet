from dataclasses import dataclass, field
import numpy as np
from LLT_function.module import FlightState, Specifications


def calculate_specifications(
    wing: dict,
    state: FlightState,
    iteration: int,  # 1始まりで渡される想定
    dihedral_angle: np.ndarray,  # (2n,)
    chord_cp: np.ndarray,  # (2n,)
    y: np.ndarray,  # (2n+1,)
    cp: np.ndarray,  # (2, 2n) -> [y_cp, z_cp]
    a1: np.ndarray,  # (2n,)
    dDp: np.ndarray,  # (2n,)
    dN: np.ndarray,  # (2n,)
    dT: np.ndarray,  # (2n,)
    dM_ac: np.ndarray,  # (2n,)
    CL_arr: np.ndarray,  # (2n,)
    Cdp_arr: np.ndarray,  # (2n,)
    Lift: np.ndarray,  # (iters,)
    Induced_Drag: np.ndarray,  # (iters,)
):
    pi = np.pi
    rad = pi / 180.0
    deg = 180.0 / pi

    n = int(wing["span_div"])
    n2 = 2 * n

    # --- ここが重要：0始まりの履歴インデックスに変換（安全ガード付き） ---
    it_idx = max(0, min(iteration - 1, len(Lift) - 1))

    dy = np.broadcast_to(np.asarray(wing["dy"], dtype=float), (n2,))
    cos = np.cos(rad * dihedral_angle)
    area = chord_cp * dy * cos  # 翼素の投影面積

    # --- S ---
    wing["S"] = float(np.sum(area))

    # --- chord_mac（左翼のみ積分→2/S で正規化）---
    wing["chord_mac"] = 2.0 / wing["S"] * float(np.sum(chord_cp[:n] * area[:n]))

    # --- 片翼面積中心 y_ ---
    wing["y_"] = 2.0 / wing["S"] * float(np.sum(cp[0, n:] * area[n:]))

    # --- b, AR ---
    wing["b"] = 2.0 * y[n2]
    wing["AR"] = (wing["b"] * wing["b"]) / wing["S"]

    # --- Cla（翼素面積重み）---
    wing["Cla"] = float(np.sum(a1 * area)) / wing["S"]

    # --- 力・モーメント合計 ---
    wing["Drag_parasite"] = float(np.sum(dDp))
    wing["L_roll"] = -float(np.sum(dN * cos * cp[0]))
    wing["M_pitch"] = float(np.sum(dM_ac + dT * cp[1]))
    wing["N_yaw"] = float(np.sum(dT * cp[0]))

    # --- 履歴から総揚力・誘導抗力（オフバイワン修正済み）---
    wing["Lift"] = float(Lift[it_idx])
    wing["Drag_induced"] = float(Induced_Drag[it_idx])
    wing["Drag"] = wing["Drag_parasite"] + wing["Drag_induced"]

    # --- 係数 ---
    qS = wing["dynamic_pressure"] * wing["S"]
    wing["CL"] = wing["Lift"] / qS
    wing["Cdp"] = wing["Drag_parasite"] / qS
    wing["CDi"] = wing["Drag_induced"] / qS
    wing["CD"] = wing["Drag"] / qS
    wing["Cm_ac"] = wing["M_pitch"] / (qS * wing["chord_mac"])

    # e と aw
    wing["e"] = (
        ((wing["CL"] ** 2) / (pi * wing["AR"])) / wing["CDi"]
        if wing["CDi"] != 0
        else np.nan
    )
    wing["aw"] = (
        rad * (deg * wing["Cla"]) / (1.0 + ((deg * wing["Cla"]) / (pi * wing["AR"])))
    )

    # 重心周り
    wing["M_pitch"] = wing["M_pitch"] + wing["Lift"] * wing["chord_mac"] * (
        wing["hspar"] - wing["hac"] - state["dh"]
    )
    wing["Cm_cg"] = wing["M_pitch"] / (qS * wing["chord_mac"])

    # --- 横・方向の安定微係数（右翼だけを足し、係数で左右対称を考慮する）---
    # 元の計算どおり、面積には上反角の cos を掛けない
    cdy = (chord_cp * dy)[n:]
    cos, sin = cos[n:], np.sin(rad * dihedral_angle[n:])
    slope, cl, cdp = a1[n:], CL_arr[n:], Cdp_arr[n:]
    y_cp = cp[0, n:]
    arm = cos * y_cp + sin * cp[1, n:]
    alpha_rad = rad * state["alpha"]
    Cx = cl * np.sin(alpha_rad) - cdp * np.cos(alpha_rad)
    Cxa = (
        slope * deg * np.sin(alpha_rad)
        + cl * np.cos(alpha_rad)
        + cdp * np.sin(alpha_rad)
    )  # [1/rad]

    S, b = wing["S"], wing["b"]

    def total(scale, values):
        return scale * float(np.sum(values * cdy))

    wing["Cyb"] = total(-2.0 / S, slope * sin**2)
    wing["Cyp"] = total(-4.0 / (S * b), slope * deg * sin * cos * y_cp)
    wing["Cyr"] = total(8.0 / (S * b), cl * sin * y_cp)
    wing["Clb"] = total(-2.0 / (S * b), slope * sin * arm)
    wing["Clp"] = total(-4.0 / (S * b * b), slope * deg * y_cp * cos * arm)
    wing["Clr"] = total(8.0 / (S * b * b), cl * y_cp * arm)
    wing["Cnb"] = total(-2.0 / (S * b), Cxa * sin * y_cp * rad)
    wing["Cnp"] = total(-4.0 / (S * b * b), Cxa * y_cp**2 * cos)
    wing["Cnr"] = total(8.0 / (S * b * b), Cx * y_cp**2)
