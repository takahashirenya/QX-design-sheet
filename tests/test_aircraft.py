"""Excelを使わない確認。厳密解や対称性と比べる。"""

import dataclasses
import math

import numpy as np
import pytest

from aircraft.control_surface import dbox_section
from aircraft.flight_model import ForcePolynomial, fit_forces
from aircraft.laminate import PlyMaterial, compressive_strength, laminate_stiffness
from aircraft.state import FlightState, atmosphere
from aircraft.tail_surface import (
    AirfoilPolynomial,
    SurfaceGeometry,
    solve_horizontal_tail,
    solve_vertical_tail,
)
from aircraft.tube_section import ellipse_tube

STATE = FlightState(
    alpha=2.0, airspeed=10.0, density=1.2, kinematic_viscosity=1.5e-5, height=2.0
)
PLY = PlyMaterial(
    e_l=140.0,
    e_t=9.0,
    g_lt=4.0,
    nu_l=0.3,
    nu_t=0.02,
    strength_l_tension=3.0,
    strength_l_compression=-1.5,
    strength_t_tension=0.07,
    strength_t_compression=-0.18,
    strength_shear=0.1,
    thickness=0.00015,
)


def surface(chord_nodes, dy):
    cl = np.zeros(15)
    cl[1] = 0.11
    cdp = np.zeros(15)
    cdp[0] = 0.01
    return SurfaceGeometry(
        chord_nodes=np.array(chord_nodes),
        dy=dy,
        chord_div=6,
        spar_position=0.25,
        ac_position=0.25,
        camber=np.zeros(9),
        airfoil=AirfoilPolynomial(cl=cl, cdp=cdp, cm=np.zeros(15)),
    )


def tail(state=STATE, dy=0.2, **changes):
    options = dict(incidence=0.0, downwash_angle=0.0, tail_arm=4.0, wing_mac=0.9)
    return solve_horizontal_tail(
        surface([0.5] * 8, dy), state, **{**options, **changes}
    )


def test_atmosphere_standard_day():
    air = atmosphere(15.0, 1013.25)
    assert air.density == pytest.approx(1.225, rel=1e-3)
    assert air.viscosity == pytest.approx(1.789e-5, rel=1e-3)
    assert air.sound_speed == pytest.approx(340.3, rel=1e-3)


def test_circular_tube_matches_closed_form():
    r_out, r_in = 50.0, 49.0
    result = ellipse_tube(r_out, r_out, r_in, r_in)
    r = (r_out + r_in) / 2.0
    assert result.ix == pytest.approx(math.pi * r**3 * 1.0, rel=1e-3)
    assert result.ix == pytest.approx(result.iy, rel=1e-9)
    assert result.torsion_constant == pytest.approx(2.0 * math.pi * r**3, rel=1e-3)
    assert result.area == pytest.approx(math.pi * (r_out**2 - r_in**2), rel=1e-3)


def test_unidirectional_laminate_recovers_ply_modulus():
    result = laminate_stiffness(PLY, [0.0] * 4)
    # Q12の扱いがExcel準拠なので、厳密な EL との差は νL・νT の2乗程度だけ残る
    assert result.ex == pytest.approx(PLY.e_l, rel=1e-2)
    assert result.gxy == pytest.approx(PLY.g_lt)
    assert result.b == pytest.approx([0.0] * 6, abs=1e-6)


def test_unidirectional_strength():
    angles = [0.0] * 4
    load = compressive_strength(PLY, angles, digits=5)
    stress = load / (4 * PLY.thickness) * 1e-9
    assert stress == pytest.approx(PLY.strength_l_compression, rel=1e-2)


def test_horizontal_tail_lift_is_symmetric_and_odd_in_alpha():
    up = tail()
    down = tail(dataclasses.replace(STATE, alpha=-2.0))
    assert up.lift > 0.0
    assert up.lift == pytest.approx(-down.lift)
    assert up.circulation == pytest.approx(up.circulation[::-1])
    assert up.pitch_moment == pytest.approx(-up.lift * 4.0)


def test_high_aspect_ratio_tail_approaches_thin_airfoil_slope():
    # リブ間隔を広げて2次元に近づける（アスペクト比112）
    result = tail(dataclasses.replace(STATE, alpha=1.0), dy=4.0)
    assert result.cl == pytest.approx(2.0 * math.pi * math.sin(math.radians(1.0)), rel=0.05)


def test_vertical_tail_slope_is_near_lifting_line_value():
    geometry = surface([0.5] * 21, 0.05)
    state = dataclasses.replace(STATE, beta=2.0)
    result, derivatives = solve_vertical_tail(geometry, state, 4.0, 0.2, 20.0, 25.0)
    assert result.lift > 0.0
    assert result.yaw_moment == pytest.approx(4.0 * result.lift)
    assert result.roll_moment == pytest.approx(-0.7 * result.lift)
    assert derivatives.cy_beta < 0.0 < derivatives.cn_beta


def test_dbox_shear_center_is_inside_the_box():
    result = dbox_section(800.0, control_ratio=0.6, naca_thickness=9.0, skin_mm=0.5)
    assert 0.0 < result.shear_center_ratio < 0.4
    assert result.fixed_chord == pytest.approx(0.32)


def test_force_fit_recovers_a_polynomial():
    """多項式から作った標本を近似すると、元の係数に戻る。"""
    degrees = (1, 2, 2)
    coefficients = np.random.default_rng(0).normal(size=(3, 18))
    truth = ForcePolynomial(coefficients, degrees)
    grid = np.meshgrid(np.linspace(6, 12, 4), np.arange(-3.0, 4.0), [0.5, 1.0, 2.0, 4.0])
    points = np.stack([g.ravel() for g in grid], axis=1)
    samples = np.array([[*p, *truth.evaluate(*p)] for p in points])
    fitted = fit_forces(samples, degrees, shift_target=False)
    np.testing.assert_allclose(fitted.coefficients, coefficients, rtol=1e-8)
    # 既定ではVBAと同じく、結果を1つずらして対応させる
    shifted = samples.copy()
    shifted[1:, 3:], shifted[0, 3:] = samples[:-1, 3:], 9.9
    shifted = np.vstack([shifted, [0.0] * 6])[: len(samples)]
    again = fit_forces(shifted, degrees)
    last = np.vstack([samples[:-1], [*samples[-1, :3], 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(
        again.coefficients,
        fit_forces(last, degrees, shift_target=False).coefficients,
        rtol=1e-8,
    )
