"""リブ型紙生成で使う既定値とExcelセル番地を定義する。"""

from dataclasses import dataclass, field, replace
from typing import Mapping


@dataclass(frozen=True)
class RibGeneratorConfig:
    """翼または尾翼のリブ型紙を生成するための設定値。"""

    mode: str
    preview: bool
    all_at_once: bool
    protrude_length: float
    peephole_length: float
    lazercutter_workspace_width: float
    TRI_DEPTH: float
    TRI_APEX_POS: float
    CARBON_TIP_INSET: float
    channel_width: float
    channel_height: float
    torelance: float
    laser_kerf_width: float
    jig_width: float
    jig_height: float
    spar_height: float
    offset_up: float
    offset_down: float
    add_carbontip_arc: bool


@dataclass(frozen=True)
class RibSheetLayout:
    """リブ型紙用シートの名前、入力セル、および任意の設定セルを定義する。"""

    sheet_name: str
    foil1name: str
    foil1rate: str
    foil2name: str
    foil2rate: str
    chordlen: str
    taper: str
    spar: str
    ishalf: str
    diam_z: str
    diam_x: str
    spar_position: str
    alpha_rib: str
    stringer: str
    ribzai_thickness: str
    plank_thickness: str
    plank_start: str
    plank_end: str
    halfline_start: str
    halfline_end: str
    balsatip_length: str
    carbontip_length: str
    koenzai_length: str
    ribset_line: str
    channel_distance: str
    hole_margin: str
    refline_offset: str
    output_folder_name: str
    setting_cells: Mapping[str, str] = field(default_factory=dict)


# 設定表の黄色セル。Excelに値があれば既定値より優先して使う。
# 空欄のときは WING_CONFIG / TAIL_CONFIG の既定値を使う。
SETTING_CELLS = {
    "mode": "AF17",
    "preview": "AF18",
    "all_at_once": "AF19",
    "protrude_length": "AF20",
    "peephole_length": "AF21",
    "lazercutter_workspace_width": "AF22",
    "TRI_DEPTH": "AF23",
    "TRI_APEX_POS": "AF24",
    "laser_kerf_width": "AF25",
    "channel_width": "AM17",
    "channel_height": "AM18",
    "torelance": "AM19",
    "jig_width": "AM20",
    "jig_height": "AM21",
    "spar_height": "AM22",
    "offset_up": "AM23",
    "offset_down": "AM24",
    "add_carbontip_arc": "AM25",
}

WING_LAYOUT = RibSheetLayout(
    sheet_name="主翼(型紙出力)",
    foil1name="AD51",
    foil1rate="AE51",
    foil2name="AF51",
    foil2rate="AG51",
    chordlen="D51",
    taper="F51",
    spar="G51",
    ishalf="H51",
    diam_z="I51",
    diam_x="J51",
    spar_position="K51",
    alpha_rib="AL51",
    stringer="AB4:AD4",
    ribzai_thickness="AG5",
    plank_thickness="AG7",
    plank_start="AG11",
    plank_end="AH11",
    halfline_start="AG12",
    halfline_end="AH12",
    balsatip_length="AK4",
    carbontip_length="AK5",
    koenzai_length="AK6",
    ribset_line="AO4:AR5",
    channel_distance="AO7:AR8",
    hole_margin="AK12",
    refline_offset="AK11",
    output_folder_name="AC27",
    setting_cells=SETTING_CELLS,
)

TAIL_LAYOUT = replace(WING_LAYOUT, sheet_name="尾翼(型紙出力)")

WING_CONFIG = RibGeneratorConfig(
    mode="lasercut",
    preview=False,
    all_at_once=False,
    protrude_length=1,
    peephole_length=10,
    lazercutter_workspace_width=600,
    TRI_DEPTH=8.0,
    TRI_APEX_POS=0.5,
    CARBON_TIP_INSET=0.45,
    channel_width=60,
    channel_height=30,
    torelance=0.1,
    # レーザーの切断幅 [mm]。外形はこの半分だけ外側へ補正する。
    laser_kerf_width=0.1,
    jig_width=100,
    jig_height=45,
    spar_height=160,
    offset_up=1.55,
    offset_down=0,
    add_carbontip_arc=False,
)

TAIL_CONFIG = replace(
    WING_CONFIG,
    mode="jig",
    spar_height=140,
    offset_up=0.454,
    offset_down=-0.46,
    add_carbontip_arc=True,
)
