"""リブ型紙用Excelシートから入力値と任意設定を読み込む。"""

from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np

from .presets import RibGeneratorConfig, RibSheetLayout


@dataclass
class RibInputData:
    """1枚以上のリブを生成するために必要なExcel入力値。"""

    foil1name_arr: Any
    foil1rate_arr: Any
    foil2name_arr: Any
    foil2rate_arr: Any
    chordlen_arr: Any
    taper_arr: Any
    spar_arr: Any
    ishalf_arr: list[bool]
    diam_z_arr: Any
    diam_x_arr: Any
    spar_position_arr: Any
    alpha_rib_arr: Any
    stringer_arr: Any
    ribzai_thickness: Any
    plank_thickness: Any
    plank_start: Any
    plank_end: Any
    halfline_start: Any
    halfline_end: Any
    balsatip_length: Any
    carbontip_length: Any
    koenzai_length: Any
    ribset_line: np.ndarray
    channel_distance: np.ndarray
    hole_margin: Any
    refline_offset: Any
    output_folder_name: Any


def _value_or_default(sheet: Any, cell: str, default: Any) -> Any:
    """セルが空欄・未定義なら既定値を返し、値があればその値を返す。"""
    try:
        value = sheet.range(cell).value
    except Exception:
        return default
    return default if value is None or value == "" else value


def _coerce_setting(value: Any, default: Any) -> Any:
    """Excel値を既定値と同じ型へ変換する。"""
    if isinstance(default, bool):
        if isinstance(value, str):
            return value.strip().lower() in ("true", "1", "yes", "on", "はい", "有")
        return bool(value)
    if isinstance(default, float):
        return float(value)
    if isinstance(default, int):
        return int(value)
    return str(value)


def load_generator_config(
    sheet: Any, default_config: RibGeneratorConfig, layout: RibSheetLayout
) -> RibGeneratorConfig:
    """設定セルに値がある項目だけをExcel値で上書きする。"""
    valid_names = {item.name for item in fields(RibGeneratorConfig)}
    overrides: dict[str, Any] = {}

    for name, cell in layout.setting_cells.items():
        if name not in valid_names:
            raise ValueError(f"未対応のリブ型紙設定名です: {name}")
        default = getattr(default_config, name)
        value = _value_or_default(sheet, cell, default)
        if value != default:
            overrides[name] = _coerce_setting(value, default)

    return replace(default_config, **overrides)


def load_rib_input_data(sheet: Any, layout: RibSheetLayout) -> RibInputData:
    """リブ型紙に必要なすべての入力値を、レイアウト定義のセルから読む。"""
    read_down = lambda name: sheet.range(getattr(layout, name)).expand("down").value

    ishalf_values = read_down("ishalf")
    return RibInputData(
        foil1name_arr=read_down("foil1name"),
        foil1rate_arr=read_down("foil1rate"),
        foil2name_arr=read_down("foil2name"),
        foil2rate_arr=read_down("foil2rate"),
        chordlen_arr=read_down("chordlen"),
        taper_arr=read_down("taper"),
        spar_arr=read_down("spar"),
        ishalf_arr=[item == "half" for item in ishalf_values],
        diam_z_arr=read_down("diam_z"),
        diam_x_arr=read_down("diam_x"),
        spar_position_arr=read_down("spar_position"),
        alpha_rib_arr=read_down("alpha_rib"),
        stringer_arr=sheet.range(layout.stringer).expand("down").value,
        ribzai_thickness=sheet.range(layout.ribzai_thickness).value,
        plank_thickness=sheet.range(layout.plank_thickness).value,
        plank_start=sheet.range(layout.plank_start).value,
        plank_end=sheet.range(layout.plank_end).value,
        halfline_start=sheet.range(layout.halfline_start).value,
        halfline_end=sheet.range(layout.halfline_end).value,
        balsatip_length=sheet.range(layout.balsatip_length).value,
        carbontip_length=sheet.range(layout.carbontip_length).value,
        koenzai_length=sheet.range(layout.koenzai_length).value,
        ribset_line=np.array(sheet.range(layout.ribset_line).value),
        channel_distance=np.array(sheet.range(layout.channel_distance).value),
        hole_margin=sheet.range(layout.hole_margin).value,
        refline_offset=sheet.range(layout.refline_offset).value,
        output_folder_name=sheet.range(layout.output_folder_name).value,
    )
