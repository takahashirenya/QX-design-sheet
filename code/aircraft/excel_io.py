"""Excel設計シート（QX-26_20260721.xlsm）との対応。セル番地はこのファイルだけに書く。

ブックに保存されている値を読むだけで、Excelは起動せず、ブックも書き換えない。
"""

import numpy as np
import openpyxl

from aircraft.laminate import PlyMaterial
from aircraft.performance import AircraftModel
from aircraft.state import FlightState
from aircraft.tail_surface import AirfoilPolynomial, SurfaceGeometry
from aircraft.whole_aircraft import AircraftConfig, LateralDerivatives, SurfaceSummary

PARAMETERS = "各種パラメータ(sht0)"
WING = "主翼(sht1)"
DEFLECTION = "たわみ・ねじり(sht2)"
TAIL = "水平尾翼(sht3)"
FIN = "垂直尾翼(sht4)"
AIRCRAFT = "全機計算(sht8)"
SPAR = "スパー寸法(sht20)"
FIN_AIRFOIL = "垂直翼型解析(sht13)"
LAMINATES = (
    "0番積層構成(sht21)",
    "1番積層構成(sht22)",
    "2番積層構成(sht23)",
    "3番積層構成(sht23) ",  # 元のシート名の末尾に空白がある
    "4番積層構成(sht27)",
    "水平尾翼積層構成(sht24)",
    "垂直尾翼積層構成(sht25)",
    "胴接積層構成(sht27)",
    "胴体積層構成(sht26)",
)
FIRST_ROW = 45  # リブごとの表の先頭行


class Workbook:
    """保存済みの計算結果を読む。空白セルは0とみなす（VBAの数値変数と同じ）。"""

    def __init__(self, path):
        self._book = openpyxl.load_workbook(path, data_only=True)

    def text(self, sheet, address):
        return self._book[sheet][address].value

    def number(self, sheet, address):
        value = self.text(sheet, address)
        if value is None:
            return 0.0
        if isinstance(value, str):
            raise ValueError(f"{sheet}!{address} が数値ではありません: {value!r}")
        return float(value)

    def block(self, sheet, address):
        """範囲を2次元配列で返す。"""
        rows = self._book[sheet][address]
        return np.array(
            [[self.number(sheet, c.coordinate) for c in row] for row in rows]
        )

    def column(self, sheet, letter, count, first_row=FIRST_ROW):
        last = first_row + count - 1
        return self.block(sheet, f"{letter}{first_row}:{letter}{last}")[:, 0]


# ---------------------------------------------------------------- 入力


def read_state(book, sheet=AIRCRAFT):
    """飛行状態。どのシートでも BB20:BB29 に同じ並びで入っている（全機計算だけ X23:X32）。"""
    if sheet == AIRCRAFT:
        values = book.column(sheet, "X", 10, first_row=23)
    else:
        values = book.column(sheet, "BB", 10, first_row=20)
    alpha, beta, airspeed, height, p, q, r, shift, elevator, rudder = values.tolist()
    return FlightState(
        alpha=alpha,
        beta=beta,
        airspeed=airspeed,
        height=height,
        p=p,
        q=q,
        r=r,
        cg_shift=shift,
        elevator=elevator,
        rudder=rudder,
        density=book.number(PARAMETERS, "D4"),
        kinematic_viscosity=book.number(PARAMETERS, "D7"),
    )


def read_wing(book):
    """主翼LLT（LLT.vlm_wing）へ渡す (Wing, State, data)。

    リポジトリのブック用の LLT.read_from_excel と同じ形の辞書を返す。
    """
    n = int(book.number(WING, "D33"))

    def panels(sheet, letter, sign=1.0):
        """右翼のリブの値をパネル中央の値にし、左翼へ折り返す。"""
        nodes = book.column(sheet, letter, n + 1)
        right = (nodes[:-1] + nodes[1:]) / 2.0
        return np.concatenate([sign * right[::-1], right])

    mixture = np.zeros((2 * n, 5))
    mixture[:, 0] = panels(WING, "K")
    mixture[:, 1] = panels(WING, "L")
    coefficients = np.zeros((3, 15, 5))  # Cl, Cdp, Cm
    for i in range(2):
        first = 21 + 3 * i
        coefficients[:, :, i] = book.block(WING, f"M{first}:AA{first + 2}")

    state = read_state(book, WING)
    dy = np.full(2 * n, book.number(WING, "D30"))
    wing = {
        "span_div": n,
        "dy": dy,
        "hspar": book.number(WING, "D31"),
        "hac": book.number(WING, "D14"),
        "dynamic_pressure": 0.0,
    }
    state = {
        "Vair": state.airspeed,
        "rho": state.density,
        "mu": state.kinematic_viscosity,  # LLTの "mu" は動粘性係数
        "alpha": state.alpha,
        "beta": state.beta,
        "p": state.p,
        "r": state.r,
        "dh": state.cg_shift,
        "hE": state.height,
    }
    data = {
        "chord_cp": panels(WING, "P"),
        "dw": panels(DEFLECTION, "N"),
        "setting_angle0": panels(WING, "I"),
        "dihedral_angle0": panels(WING, "J", sign=-1.0),
        "Eix": panels(DEFLECTION, "L"),
        "GJ": panels(DEFLECTION, "M"),
        "foil_mixture": mixture,
        "Cl_coef": coefficients[0],
        "Cdp_coef": coefficients[1],
        "Cm_coef": coefficients[2],
    }
    return wing, state, data


def read_surface_geometry(book, sheet):
    """水平尾翼または垂直尾翼の形状と翼型。"""
    n = int(book.number(sheet, "D33"))
    cl, cdp, cm = book.block(sheet, "M21:AA23")
    return SurfaceGeometry(
        chord_nodes=book.column(sheet, "P", n + 1),
        dy=book.number(sheet, "D30"),
        chord_div=int(book.number(sheet, "AR5")),
        spar_position=book.number(sheet, "D31"),
        ac_position=book.number(sheet, "D14"),
        camber=book.block(sheet, "AD22:AL22")[0],
        airfoil=AirfoilPolynomial(cl=cl, cdp=cdp, cm=cm),
    )


def read_tail_incidence(book):
    return book.number(AIRCRAFT, "N9")


def read_tail_downwash(book):
    """水平尾翼位置の吹きおろし角 [deg]。T字尾翼では0。"""
    if book.text(AIRCRAFT, "N19") == "Conventional":
        return 2.0 * book.number(AIRCRAFT, "S20")
    return 0.0


def read_surface_summary(book, sheet):
    """翼ごとのシートに保存されている計算結果（AR列）。"""
    n = lambda address: book.number(sheet, address)  # noqa: E731
    return SurfaceSummary(
        area=n("AR7"),
        span=n("AR8"),
        aspect_ratio=n("AR9"),
        mac=n("AR10"),
        area_centroid=n("AR11"),
        efficiency=n("AR12"),
        lift_slope=n("AR14"),
        cl=n("AR15"),
        cdp=n("AR16"),
        cd=n("AR18"),
        cm_ac=n("D20"),
        drag=n("AR29"),
        roll_moment=n("AR30"),
        pitch_moment=n("AR31"),
        yaw_moment=n("AR32"),
    )


LATERAL_CELLS = {
    "cy_beta": "AR19",
    "cl_beta": "AR20",
    "cl_p": "AR21",
    "cn_p": "AR22",
    "cl_r": "AR23",
    "cn_r": "AR24",
    "cy_p": "AR33",
    "cy_r": "AR34",
    "cn_beta": "AR35",
}


def read_lateral_derivatives(book, sheet):
    return LateralDerivatives(
        **{name: book.number(sheet, cell) for name, cell in LATERAL_CELLS.items()}
    )


def read_aircraft_config(book):
    n = lambda address: book.number(AIRCRAFT, address)  # noqa: E731
    return AircraftConfig(
        airframe_mass=n("I4"),
        pilot_mass=n("I5"),
        gravity=n("X5"),
        cg_position=n("I29"),
        cg_height=n("I28"),
        wing_ac=n("S17"),
        ixx=n("I13"),
        iyy=n("I14"),
        izz=n("I15"),
        ixz=n("I18"),
        tail_arm=n("N4"),
        fin_arm=n("N6"),
        fin_bottom_height=n("S34"),
        tail_type=book.text(AIRCRAFT, "N19"),
        tail_efficiency=n("N17"),
        elevator_effectiveness=n("N37"),
        rudder_effectiveness=n("N38"),
        cowl_cd=n("I34"),
        cowl_area=n("N33"),
        cowl_length=n("I36"),
        cowl_incidence=n("I37"),
        cowl_volume=n("I38"),
        body_cd=n("D26"),
        body_area=n("N34"),
        interference=n("D27"),
        max_cl=n("D13"),
        platform_height=n("X37"),
    )


def read_calculated_fin_bottom(book):
    """垂直尾翼の保存値を計算したときに使われた、下端の高さ zf [m]。

    Clβ = Cyβ・(zf + y_)/b から逆算する。
    """
    arm = book.number(FIN, "AR20") / book.number(FIN, "AR19")
    return arm * book.number(WING, "AR8") - book.number(FIN, "AR11")


def read_cowl_polynomial(book):
    """カウルの抗力計算に使う、垂直尾翼翼型の Cdp 多項式（15項）。"""
    return book.block(FIN_AIRFOIL, "G4:U4")[0]


def read_laminate(book, sheet):
    """(材料, 積層角のリスト, 強度計算の有効桁数)"""
    n = lambda address: book.number(sheet, address)  # noqa: E731
    count = int(n("I29"))
    first = openpyxl.utils.column_index_from_string("X")
    letters = [openpyxl.utils.get_column_letter(first + i) for i in range(count)]
    material = PlyMaterial(
        strength_l_tension=n("D4"),
        strength_t_tension=n("D7"),
        strength_l_compression=n("D10"),
        e_l=n("D11"),
        nu_l=n("D12"),
        strength_t_compression=n("D13"),
        e_t=n("D14"),
        nu_t=n("D15"),
        strength_shear=n("D16"),
        g_lt=n("D17"),
        thickness=n("D20"),
    )
    return material, [n(f"{c}4") for c in letters], int(n("D35"))


def read_spar_dimensions(book):
    """リブ位置ごとの [外径長半軸, 外径短半軸, 内径長半軸, 内径短半軸] [mm] と周方向分割数。"""
    rows = int(book.number(SPAR, "D33")) + 1
    last = FIRST_ROW + rows - 1
    return book.block(SPAR, f"F{FIRST_ROW}:I{last}"), int(book.number(SPAR, "D26"))


def read_control_surface(book):
    """垂直尾翼舵面の入力。(コード長 [mm], 翼根 cf/c, 翼端 cf/c, NACA00XX, 外板厚 [mm])"""
    n = int(book.number(FIN, "AR4"))
    return (
        book.column(FIN, "P", n + 1) * 1000.0,
        book.number(FIN, "S6"),
        book.number(FIN, "S7"),
        book.number(FIN, "D22"),
        book.number(FIN, "D23"),
    )


# ---------------------------------------------------------------- 比較する計算結果のセル

# 名前は LLT の Specifications のもの
WING_CELLS = {
    "S": "AR7",
    "b": "AR8",
    "AR": "AR9",
    "chord_mac": "AR10",
    "y_": "AR11",
    "e": "AR12",
    "Cla": "AR13",
    "aw": "AR14",
    "CL": "AR15",
    "Cdp": "AR16",
    "CDi": "AR17",
    "CD": "AR18",
    "Cm_ac": "D20",
    "Lift": "AR26",
    "Drag_parasite": "AR27",
    "Drag_induced": "AR28",
    "Drag": "AR29",
    "M_pitch": "AR31",
    "Cyb": "AR19",
    "Clb": "AR20",
    "Clp": "AR21",
    "Cnp": "AR22",
    "Clr": "AR23",
    "Cnr": "AR24",
    "Cyp": "AR33",
    "Cyr": "AR34",
    "Cnb": "AR35",
}

SURFACE_CELLS = {
    "area": "AR7",
    "span": "AR8",
    "aspect_ratio": "AR9",
    "mac": "AR10",
    "area_centroid": "AR11",
    "efficiency": "AR12",
    "cla": "AR13",
    "lift_slope": "AR14",
    "cl": "AR15",
    "cdp": "AR16",
    "cdi": "AR17",
    "cd": "AR18",
    "cm_ac": "D20",
    "lift": "AR26",
    "drag_parasite": "AR27",
    "drag_induced": "AR28",
    "drag": "AR29",
    "roll_moment": "AR30",
    "pitch_moment": "AR31",
    "yaw_moment": "AR32",
}

STRIP_COLUMNS = {
    "alpha_effective": "T",
    "reynolds": "U",
    "section_cl": "V",
    "section_cdp": "W",
    "section_cm_ac": "X",
    "section_cm_spar": "AA",
    "circulation": "AK",
    "downwash": "AL",
    "alpha_induced": "AM",
}

SECTION_COLUMNS = {
    "ix": "J",
    "iy": "K",
    "torsion_constant": "L",
    "area": "M",
    "enclosed_area": "N",
    "perimeter": "O",
}

DBOX_COLUMNS = {
    "control_ratio": "AP",
    "fixed_chord": "AQ",
    "shear_center_ratio": "AR",
    "hinge_to_shear_center": "AS",
    "ix": "AT",
    "torsion_constant": "AV",
    "perimeter": "AW",
    "area": "AX",
    "enclosed_area": "AY",
}

LAMINATE_CELLS = {
    "q": ("I22", "I23", "I24", "I25"),
    "a": ("I4", "I5", "I6", "I7", "I8", "I9"),
    "b": ("I10", "I11", "I12", "I13", "I14", "I15"),
    "d": ("I16", "I17", "I18", "I19", "I20", "I21"),
    "thickness": ("I33",),
    "ex": ("I26",),
    "gxy": ("I27",),
}
LAMINATE_STRENGTH_CELL = "D36"

AIRCRAFT_CELLS = {
    "mass": "I6",
    "weight": "I7",
    "stall_speed": "D6",
    "platform_speed": "D7",
    "min_drag_speed": "D8",
    "tail_volume": "N13",
    "fin_volume": "N15",
    "downwash_slope": "N16",
    "cl": "D12",
    "cd": "D21",
    "cdp": "N23",
    "cm": "D30",
    "lift_drag_wing": "D28",
    "lift_drag": "D29",
    "neutral_point": "P70",
    "lift": "D31",
    "drag": "D33",
    "excess_lift": "D35",
    "roll_moment": "D36",
    "pitch_moment": "D37",
    "yaw_moment": "D38",
    "cl_alpha": "J54",
    "cl_elevator": "J55",
    "cd_alpha": "J57",
    "cm_alpha": "J59",
    "cm_elevator": "J60",
    "cm_q": "J72",
    "cm_alpha_dot": "J73",
    "cy_beta": "J61",
    "cy_rudder": "J62",
    "roll_beta": "J63",
    "roll_rudder": "J64",
    "yaw_beta": "J65",
    "yaw_rudder": "J66",
    "roll_p": "J70",
    "roll_r": "J71",
    "yaw_p": "J74",
    "yaw_r": "J75",
    "cy_p": "J76",
    "cy_r": "J77",
    "trim_mass": "X44",
    "path_angle": "X47",
    "pitch_angle": "X52",
    "x_u": "D43",
    "x_alpha": "D44",
    "z_u": "D45",
    "z_alpha": "D46",
    "z_elevator": "D47",
    "m_alpha": "D49",
    "m_elevator": "D50",
    "m_q": "D51",
    "m_alpha_dot": "D52",
    "y_beta": "D63",
    "y_rudder": "D64",
    "l_beta": "D65",
    "l_rudder": "D66",
    "l_p": "D67",
    "l_r": "D68",
    "n_beta": "D69",
    "n_rudder": "D70",
    "n_p": "D71",
    "n_r": "D72",
    "y_p": "D73",
    "y_r": "D74",
    "short_period_omega": "X64",
    "short_period_damping": "X65",
    "short_period_omega_d": "X66",
    "short_period_period": "X67",
    "phugoid_omega": "X68",
    "phugoid_damping": "X69",
    "phugoid_omega_d": "X70",
    "phugoid_period": "X71",
    "dutch_roll_omega": "X72",
    "dutch_roll_damping": "X73",
    "dutch_roll_omega_d": "X74",
    "dutch_roll_period": "X75",
    "spiral_inverse_time": "X76",
    "spiral_double_time": "X77",
    "roll_inverse_time": "X78",
}
COWL_CD_CELL = "D26"


# ---------------------------------------------------------------- 全機の解析

PLANE_ANALYSIS = "全機解析(sht9)"


def read_aircraft_model(book):
    """条件を変えて繰り返し計算するための、機体全体の情報。"""
    wing, _, data = read_wing(book)
    return AircraftModel(
        wing=wing,
        wing_data=data,
        tail=read_surface_geometry(book, TAIL),
        fin=read_surface_geometry(book, FIN),
        config=read_aircraft_config(book),
        tail_incidence=read_tail_incidence(book),
        cowl_polynomial=read_cowl_polynomial(book),
        cowl_cm=book.number(AIRCRAFT, "I35"),
        cm_elevator=book.number(AIRCRAFT, "J60"),
    )


def read_control_method(book):
    """つり合わせ方。重心移動なら True、エレベータなら False。"""
    return book.text(PLANE_ANALYSIS, "AR42") == "重心移動"
