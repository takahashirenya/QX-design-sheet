"""概念設計シートの早見表。引数は数値でも、numpy の配列でもよい。"""


def wing_loading(mass, area):
    """翼面荷重 [kg/m^2]。mass: 全備重量 [kg]、area: 翼面積 [m^2]。"""
    return mass / area


def required_lift_coefficient(loading, airspeed, density, gravity):
    """水平飛行に必要な揚力係数。loading [kg/m^2]、airspeed [m/s]。"""
    return loading * gravity * (1.0 / (0.5 * density * airspeed * airspeed))


def aspect_ratio(span, area):
    return span * span / area


def flap_effectiveness(chord_ratio, gap=False):
    """舵面の大きさ cf/c に対する、舵角あたりのゼロ揚力角の変化 ∂α0/∂δf。

    gap: 安定板と舵面の間に隙間があるか。あると15%小さくなる。
    出典: Raymer, Aircraft Design: A Conceptual Approach, p.598, eq.(16.18)
    """
    slope = 1.576 * chord_ratio**3 - 3.458 * chord_ratio**2 + 2.882 * chord_ratio
    return slope * 0.85 if gap else slope
