"""飛行状態と大気。VBAの構造体 variables とシート「各種パラメータ」に対応する。"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Atmosphere:
    density: float  # 空気密度 ρ [kg/m^3]
    viscosity: float  # 粘性係数 μ [N・s/m^2]
    kinematic_viscosity: float  # 動粘性係数 ν [m^2/s]
    sound_speed: float  # 音速 [m/s]


def atmosphere(temperature_c, pressure_hpa, gas_constant=287.0, heat_ratio=1.4):
    """気温[℃]と気圧[hPa]から大気の物性を求める（粘性係数はサザーランドの式）。"""
    t = 273.15 + temperature_c
    density = pressure_hpa * 100.0 / (gas_constant * t)
    viscosity = 1.458e-6 * t**1.5 / (t + 110.4)
    return Atmosphere(
        density=density,
        viscosity=viscosity,
        kinematic_viscosity=viscosity / density,
        sound_speed=math.sqrt(heat_ratio * gas_constant * t),
    )


@dataclass(frozen=True)
class FlightState:
    alpha: float  # 全機迎角 [deg]
    airspeed: float  # 対気速度 [m/s]
    density: float  # 空気密度 [kg/m^3]
    kinematic_viscosity: float  # 動粘性係数 [m^2/s]
    height: float = 0.0  # 対地高度 [m]
    beta: float = 0.0  # 横滑り角 [deg]
    p: float = 0.0  # ロール角速度 [deg/s]
    q: float = 0.0  # ピッチ角速度 [deg/s]
    r: float = 0.0  # ヨー角速度 [deg/s]
    cg_shift: float = 0.0  # 重心移動量 dh [-]（主翼の平均空力翼弦長比）
    elevator: float = 0.0  # エレベータ舵角 [deg]
    rudder: float = 0.0  # ラダー舵角 [deg]

    @property
    def dynamic_pressure(self):
        """動圧 [N/m^2]"""
        return 0.5 * self.density * self.airspeed**2
