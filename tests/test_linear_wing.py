"""線形LLTを、Excelと一致を確認済みの LLT_function の部品で組んだ計算と比べる。

Excelには線形計算の保存値がないため、VBA「線形VLM_wing」と同じ順序で部品を呼び出し、
行列で書き直した linear_wing と同じ値になることを確かめる。
"""

import math

import numpy as np
import pytest
from LLT_function.calculate_aero import calculate_aero
from LLT_function.calculate_alpha_effective import calculation_alpha_effective
from LLT_function.calculate_cp import calculation_cp
from LLT_function.calculate_downwash import calculation_downwash
from LLT_function.calculate_force import calculation_force
from LLT_function.calculate_Re import calculate_Re
from LLT_function.calculate_specifications import calculate_specifications
from LLT_function.calculaton_yz import calculation_yz
from LLT_function.culculate_phi_theta import calculation_phi_theta

from aircraft.linear_wing import solve_linear_wing


def _case():
    n = 8
    side = np.repeat([-1.0, 1.0], n)
    station = np.abs(np.arange(2 * n) - n + 0.5) / n
    mixture = np.zeros((2 * n, 5))
    mixture[:, 0], mixture[:, 1] = 1.0 - station, station
    cl, cdp, cm = np.zeros((3, 15, 5))
    cl[:3, 0], cl[:3, 1] = (0.5, 0.11, 0.0005), (0.4, 0.10, 0.0003)
    cdp[:3, 0], cdp[:3, 1] = (0.012, 1e-4, 6e-5), (0.013, 2e-4, 5e-5)
    cdp[9, :2] = -4e-9
    cm[:2, 0], cm[:2, 1] = (-0.10, 2e-4), (-0.08, 1e-4)
    wing = {"span_div": n, "dy": np.full(2 * n, 1.2), "hspar": 0.35, "hac": 0.25}
    state = {
        "Vair": 9.0,
        "rho": 1.16,
        "mu": 1.6e-5,
        "alpha": 1.0,
        "beta": 2.0,
        "p": 3.0,
        "r": 4.0,
        "dh": 0.01,
        "hE": 3.0,
    }
    data = {
        "chord_cp": 1.0 - 0.5 * station,
        "dw": np.full(2 * n, 12.0),
        "setting_angle0": 3.0 - 2.0 * station,
        "dihedral_angle0": side * 4.0 * station,
        "Eix": 4.0e4 * (1.1 - station),
        "GJ": 1.0e4 * (1.1 - station),
        "foil_mixture": mixture,
        "Cl_coef": cl,
        "Cdp_coef": cdp,
        "Cm_coef": cm,
    }
    return wing, state, data


def _influence_like_vba(y, z, dihedral, half, height):
    """VBAの式を1組ずつ計算した影響係数。"""
    n2 = len(y)
    angle = np.radians(dihedral)
    result = np.zeros((n2, n2))
    for i in range(n2):
        for j in range(n2):
            dy, dz = y[i] - y[j], z[i] - z[j]
            dzm = z[i] + z[j] + 2.0 * height
            c, s, h = math.cos(angle[j]), math.sin(angle[j]), half[j]
            yp, zp = dy * c + dz * s, -dy * s + dz * c
            ym, zm = dy * c - dzm * s, dy * s + dzm * c
            rp, rm = math.hypot(yp - h, zp), math.hypot(yp + h, zp)
            rpm, rmm = math.hypot(ym - h, zm), math.hypot(ym + h, zm)
            minus, plus = angle[i] - angle[j], angle[i] + angle[j]
            result[i, j] = (
                (-(yp - h) / rp**2 + (yp + h) / rm**2) * math.cos(minus)
                + (-zp / rp**2 + zp / rm**2) * math.sin(minus)
                + ((ym - h) / rpm**2 - (ym + h) / rmm**2) * math.cos(plus)
                + (zm / rpm**2 - zm / rmm**2) * math.sin(plus)
            )
    return result


def _moments_like_vba(n, dn, dt, dm, dw, dihedral, cp, y, z):
    """VBAの二重ループどおりに足した、リブ位置の曲げモーメントとトルク。"""
    bending, torque = np.zeros((2, 2 * n + 1))
    angle = np.radians(dihedral)
    for i in range(1, n + 1):
        for node, panels in ((i, range(i)), (2 * n - i, range(2 * n - i, 2 * n))):
            for k in panels:
                arm_y, arm_z = abs(cp[0, k] - y[node]), abs(cp[1, k] - z[node])
                bending[node] += (dn[k] * math.cos(angle[k]) - dw[k]) * arm_y
                bending[node] += dn[k] * math.sin(abs(angle[k])) * arm_z
                torque[node] += dm[k] + dt[k] * (cp[1, k] - z[node])
    bending[n] *= 0.5
    torque[n] *= 0.5
    return bending, torque


def _like_vba(wing, state, data):
    wing = dict(wing, dynamic_pressure=0.5 * state["rho"] * state["Vair"] ** 2)
    n2 = 2 * wing["span_div"]
    setting, dihedral, alpha, reynolds, wi = np.zeros((5, n2))
    phi, theta, deflection, y, z = np.zeros((5, n2 + 1))
    cp = np.zeros((3, n2))
    half = wing["dy"] / 2.0
    lift, induced = np.zeros((2, 3))

    def aero():
        return calculate_aero(
            wing,
            state,
            cp[1:],
            data["chord_cp"],
            setting,
            alpha,
            reynolds,
            dihedral,
            data["foil_mixture"],
            data["Cl_coef"],
            data["Cdp_coef"],
            data["Cm_coef"],
        )

    for i in range(3):
        angles = (data["setting_angle0"], setting, phi)
        calculation_yz(
            wing,
            state,
            *angles,
            data["dihedral_angle0"],
            dihedral,
            theta,
            y,
            z,
            y_center=0.0,
            z_center=0.0,
        )
        calculation_cp(wing, state, cp, y, z)
        influence = _influence_like_vba(cp[1], cp[2], dihedral, half, state["hE"])
        alpha_induced = np.zeros(n2)
        limits = {"alpha_max": 20.0, "alpha_min": -10.0}
        calculation_alpha_effective(
            wing, state, alpha, alpha_induced, cp, dihedral, setting, **limits
        )
        calculate_Re(wing, state, reynolds, cp, data["chord_cp"], 1e6, 1e5)
        result = aero()
        cl, a1 = result[0], result[4]
        speed = state["Vair"] - math.radians(state["r"]) * cp[1]
        circulation = np.linalg.solve(
            influence + np.diag(8.0 * math.pi / (data["chord_cp"] * a1)),
            4.0 * math.pi * speed * cl / a1,
        )
        calculation_downwash(
            wing, state, circulation, influence, cp, alpha_induced, wi
        )
        calculation_alpha_effective(
            wing, state, alpha, alpha_induced, cp, dihedral, setting, **limits
        )
        cl, cdp, _, _, a1, _, _, dn, dt, _, ddp, dm_cg, dm_ac = aero()
        calculation_force(
            wing,
            state,
            i,
            lift,
            induced,
            cp,
            circulation,
            dihedral,
            wi,
            cl,
            data["chord_cp"],
        )
        bending, torque = _moments_like_vba(
            wing["span_div"], dn, dt, dm_cg, data["dw"], dihedral, cp[1:], y, z
        )
        calculation_phi_theta(
            wing,
            state,
            deflection=deflection,
            theta=theta,
            phi=phi,
            bending_moment=bending,
            torque=torque,
            eix=data["Eix"],
            gj=data["GJ"],
        )
    wing["dynamic_pressure"] = 0.5 * state["rho"] * state["Vair"] ** 2
    calculate_specifications(
        wing,
        state,
        3,
        dihedral,
        data["chord_cp"],
        y,
        cp[1:],
        a1,
        ddp,
        dn,
        dt,
        dm_ac,
        cl,
        cdp,
        lift,
        induced,
    )
    wing.update(circulation=circulation, theta=theta, phi=phi)
    return wing


def test_matches_the_steps_of_the_vba():
    case = _case()
    expected = _like_vba(*case)
    result = solve_linear_wing(*case)
    for name in ("circulation", "theta", "phi", "Lift", "Drag_induced", "Drag"):
        assert result[name] == pytest.approx(expected[name], rel=1e-9), name
    for name in ("L_roll", "M_pitch", "N_yaw", "Cm_ac", "b", "y_", "e", "Clb", "Cnr"):
        assert result[name] == pytest.approx(expected[name], rel=1e-9), name
    assert result["epsilon"] == pytest.approx(expected["epsilon"], rel=1e-9)
