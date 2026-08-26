"""リブの各出力モードで共通して受け渡す作図データを定義する。"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..presets import RibGeneratorConfig


@dataclass
class RibDrawingContext:
    """1枚のリブを描画するために必要な値をまとめる。"""

    msp: Any
    geo: Any
    dat_out: np.ndarray
    point_ref: np.ndarray
    plank_thickness: float
    stringer_arr: Any
    spar_center: np.ndarray
    alpha_rib: float
    is_half: bool
    koenzai_length: float
    carbontip_length: float
    balsatip_length: float
    diam_x: float
    diam_z: float
    hole_margin: float
    chord: float
    taper: str
    refline_offset: float
    do_ribset: bool
    ribset_line_offsets: np.ndarray
    spar_x: float
    spar: str
    channel_distances: np.ndarray
    rib_id: int
    config: RibGeneratorConfig
