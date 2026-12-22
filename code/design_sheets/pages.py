"""計算シートの項目と配置。セル番地に当たる行と列は、このファイルだけに書く。

項目の key は、aircraft フォルダの dataclass の属性名と同じにしてある。
"""

from design_sheets.layout import Button, Chart, Form, Grid, Item, Page

PLIES = 20  # 1本の桁で入力できる層の数

# ---------------------------------------------------------------- 全機計算

_STATE = (
    Item("airspeed", "機速", "V", "m/s"),
    Item("alpha", "全機迎角", "α", "deg"),
    Item("beta", "横滑り角", "β", "deg", default=0.0),
    Item("height", "対地高度", "hE", "m"),
    Item("p", "ロール角速度", "p", "deg/s", default=0.0),
    Item("q", "ピッチ角速度", "q", "deg/s", default=0.0),
    Item("r", "ヨー角速度", "r", "deg/s", default=0.0),
    Item("cg_shift", "重心移動量", "dh", "-", default=0.0),
    Item("elevator", "エレベータ舵角", "δe", "deg", default=0.0),
    Item("rudder", "ラダー舵角", "δr", "deg", default=0.0),
)
_MASS = (
    Item("airframe_mass", "機体重量", "-", "kg"),
    Item("pilot_mass", "パイロット重量", "-", "kg"),
    Item("cg_position", "重心位置", "hcg", "-"),
    Item("cg_height", "重心の高さ", "Zcg", "m"),
    Item("ixx", "慣性モーメント", "Ixx", "kg・m^2"),
    Item("iyy", "慣性モーメント", "Iyy", "kg・m^2"),
    Item("izz", "慣性モーメント", "Izz", "kg・m^2"),
    Item("ixz", "慣性乗積", "Ixz", "kg・m^2"),
)
_TAIL_LAYOUT = (
    Item("tail_type", "尾翼形式", choices=("T-Tail", "Conventional"), default="T-Tail"),
    Item("tail_arm", "全機cg－水平ac間距離", "lt", "m"),
    Item("fin_arm", "全機cg－垂直ac間距離", "lf", "m"),
    Item("fin_bottom_height", "垂直尾翼下端の高さ", "zf", "m"),
    Item("tail_incidence", "水平尾翼取り付け角", "i", "deg"),
    Item("tail_efficiency", "水平尾翼効率", "η", default=1.0),
    Item("elevator_effectiveness", "エレベータの舵面効率", "τe", default=1.0),
    Item("rudder_effectiveness", "ラダーの舵面効率", "τr", default=1.0),
)
_BODY = (
    Item("cowl_cd", "カウル抗力係数（α=0）", "CD0_cowl"),
    Item("cowl_area", "カウル代表面積", "Sc", "m^2"),
    Item("cowl_length", "カウル全長", "l", "m"),
    Item("cowl_incidence", "カウル取り付け角", "α", "deg", default=0.0),
    Item("cowl_volume", "カウル体積", "Δ", "m^3"),
    Item("body_cd", "胴体抗力係数", "CD_body"),
    Item("body_area", "胴体代表面積", "Sb", "m^2"),
    Item("interference", "干渉抗力の係数", "-", default=1.2),
)
_OTHERS = (
    Item("wing_ac", "主翼空力中心", "hac", default=0.25),
    Item("max_cl", "全機の最大揚力係数", "CLmax"),
    Item("platform_height", "プラットホーム高さ", "h", "m", default=10.5),
)
_COEFFICIENTS = (
    Item("mass", "全備重量", "m", "kg"),
    Item("stall_speed", "失速速度", "Vs", "m/s"),
    Item("platform_speed", "最大速度", "Vd", "m/s"),
    Item("min_drag_speed", "抗力最小速度", "V_Dmin", "m/s"),
    Item("tail_volume", "水平尾翼容積比", "VH"),
    Item("fin_volume", "垂直尾翼容積比", "VF"),
    Item("downwash_slope", "吹きおろし角の変化率", "∂ε/∂α"),
    Item("neutral_point", "全機空力中心位置", "hn"),
    Item("cl", "揚力係数", "CL"),
    Item("cd", "抗力係数", "CD"),
    Item("cdp", "有害抗力係数", "CDp"),
    Item("cm", "ピッチングモーメント係数", "Cm"),
    Item("lift_drag_wing", "揚抗比（翼）", "L/D"),
    Item("lift_drag", "揚抗比（全機）", "L/D"),
    Item("lift", "揚力", "L", "N"),
    Item("drag", "抗力", "D", "N"),
    Item("excess_lift", "余剰揚力", "ΔL", "kgf"),
    Item("roll_moment", "ローリングモーメント", "L", "N・m"),
    Item("pitch_moment", "ピッチングモーメント", "M", "N・m"),
    Item("yaw_moment", "ヨーイングモーメント", "N", "N・m"),
    Item("trim_mass", "つり合う重量", "m", "kg"),
    Item("path_angle", "経路角", "γ0", "deg"),
    Item("pitch_angle", "姿勢角", "θ0", "deg"),
)
_LONGITUDINAL = (
    Item("cl_alpha", "揚力 迎角", "CLα", "1/deg"),
    Item("cl_elevator", "揚力 エレベータ", "CLδe", "1/deg"),
    Item("cd_alpha", "抗力 迎角", "CDα", "1/deg"),
    Item("cm_alpha", "縦揺れ 迎角", "Cmα", "1/deg"),
    Item("cm_elevator", "縦揺れ エレベータ", "Cmδe", "1/deg"),
    Item("cm_q", "縦揺れ 縦揺れ角速度", "Cmq", "1/rad"),
    Item("cm_alpha_dot", "縦揺れ 迎角の変化", "Cmα̇", "1/rad"),
    Item("x_u", "有次元", "Xu", "1/s"),
    Item("x_alpha", "有次元", "Xα", "m/(s^2・deg)"),
    Item("z_u", "有次元", "Zu", "deg/m"),
    Item("z_alpha", "有次元", "Zα", "1/s"),
    Item("z_elevator", "有次元", "Zδe", "1/s"),
    Item("m_alpha", "有次元", "Mα", "1/s^2"),
    Item("m_elevator", "有次元", "Mδe", "1/s^2"),
    Item("m_q", "有次元", "Mq", "1/s"),
    Item("m_alpha_dot", "有次元", "Mα̇", "1/s"),
)
_LATERAL = (
    Item("cy_beta", "横力 横滑り", "Cyβ", "1/deg"),
    Item("cy_rudder", "横力 ラダー", "Cyδr", "1/deg"),
    Item("cy_p", "横力 横揺れ角速度", "Cyp", "1/rad"),
    Item("cy_r", "横力 偏揺れ角速度", "Cyr", "1/rad"),
    Item("roll_beta", "横揺れ 横滑り", "Clβ", "1/deg"),
    Item("roll_rudder", "横揺れ ラダー", "Clδr", "1/deg"),
    Item("roll_p", "横揺れ 横揺れ角速度", "Clp", "1/rad"),
    Item("roll_r", "横揺れ 偏揺れ角速度", "Clr", "1/rad"),
    Item("yaw_beta", "偏揺れ 横滑り", "Cnβ", "1/deg"),
    Item("yaw_rudder", "偏揺れ ラダー", "Cnδr", "1/deg"),
    Item("yaw_p", "偏揺れ 横揺れ角速度", "Cnp", "1/rad"),
    Item("yaw_r", "偏揺れ 偏揺れ角速度", "Cnr", "1/rad"),
    Item("y_beta", "有次元", "Yβ", "1/s"),
    Item("y_rudder", "有次元", "Yδr", "1/s"),
    Item("y_p", "有次元", "Yp"),
    Item("y_r", "有次元", "Yr"),
    Item("l_beta", "有次元", "Lβ'", "1/s^2"),
    Item("l_rudder", "有次元", "Lδr'", "1/s^2"),
    Item("l_p", "有次元", "Lp'", "1/s"),
    Item("l_r", "有次元", "Lr'", "1/s"),
    Item("n_beta", "有次元", "Nβ'", "1/s^2"),
    Item("n_rudder", "有次元", "Nδr'", "1/s^2"),
    Item("n_p", "有次元", "Np'", "1/s"),
    Item("n_r", "有次元", "Nr'", "1/s"),
)
_MODES = (
    Item("short_period_omega", "短周期モード 固有角振動数", "ωsp", "rad/s"),
    Item("short_period_damping", "短周期モード 減衰比", "ζsp"),
    Item("short_period_period", "短周期モード 周期", "Tsp", "s"),
    Item("phugoid_omega", "フゴイドモード 固有角振動数", "ωp", "rad/s"),
    Item("phugoid_damping", "フゴイドモード 減衰比", "ζp"),
    Item("phugoid_period", "フゴイドモード 周期", "Tp", "s"),
    Item("dutch_roll_omega", "ダッチロール 固有角振動数", "ωnd", "rad/s"),
    Item("dutch_roll_damping", "ダッチロール 減衰比", "ζnd"),
    Item("dutch_roll_period", "ダッチロール 周期", "Td", "s"),
    Item("spiral_inverse_time", "スパイラルモード", "1/Ts", "1/s"),
    Item("spiral_double_time", "スパイラル 2倍になる時間", "T2", "s"),
    Item("roll_inverse_time", "ロールモード", "1/TR", "1/s"),
)

AIRCRAFT = Page(
    "全機計算",
    "全機計算",
    notes=(
        "主翼は「主翼(平面形結果)」、尾翼は「尾翼(平面形)」、空気の状態は「パラメーター」の値を使います。",
        "青いセルは計算結果です。オレンジのセルを変えたら、もう一度ボタンを押してください。",
    ),
    blocks=(
        Form("state", "飛行条件", _STATE, 6, 2),
        Form("mass", "重量と重心", _MASS, 20, 2),
        Form("others", "その他", _OTHERS, 32, 2),
        Form("tail", "尾翼の配置", _TAIL_LAYOUT, 6, 7),
        Form("body", "カウルと胴体", _BODY, 20, 7),
        Form("coefficients", "全機の諸元と係数", _COEFFICIENTS, 6, 12, output=True),
        Form("longitudinal", "縦の微係数", _LONGITUDINAL, 6, 17, output=True),
        Form("modes", "運動モード", _MODES, 26, 17, output=True),
        Form("lateral", "横・方向の微係数", _LATERAL, 6, 22, output=True),
    ),
    buttons=(
        Button("全機計算", "run_aircraft", 2, 7),
        Button("重心・慣性を取り込む", "copy_mass_properties", 2, 9),
    ),
)

# ---------------------------------------------------------------- 尾翼

_SURFACE = (
    Item("spacing", "リブ間隔", "Δy", "m"),
    Item("spar_position", "桁位置", "hspar"),
    Item("ac_position", "空力中心位置", "hac", default=0.25),
    Item("chord_div", "コード方向分割数", "m", default=10),
)
_SECTIONS = (
    Item("position", "位置", "y", "m"),
    Item("chord", "コード長", "c", "m"),
)
_SURFACE_RESULT = (
    Item("area", "翼面積", "S", "m^2"),
    Item("span", "翼幅", "b", "m"),
    Item("aspect_ratio", "アスペクト比", "AR"),
    Item("mac", "平均空力翼弦長", "cMAC", "m"),
    Item("efficiency", "翼効率", "e"),
    Item("cla", "二次元揚力傾斜", "Clα", "1/deg"),
    Item("lift_slope", "三次元揚力傾斜", "aw", "1/deg"),
    Item("cl", "揚力係数", "CL"),
    Item("cdp", "有害抗力係数", "CDp"),
    Item("cdi", "誘導抗力係数", "CDi"),
    Item("cd", "抗力係数", "CD"),
    Item("cm_ac", "ピッチングモーメント係数", "Cm"),
    Item("lift", "揚力（垂直尾翼は横力）", "L", "N"),
    Item("drag", "抗力", "D", "N"),
)
_RUDDER = (
    Item("root_ratio", "翼根の舵面比", "cf/c"),
    Item("tip_ratio", "翼端の舵面比", "cf/c"),
    Item("naca", "翼厚比（NACA00XX）", "XX", "%"),
    Item("skin", "外板厚", "t", "mm"),
)
_DBOX = (
    Item("position", "位置", "y", "m"),
    Item("control_ratio", "舵面比", "cf/c"),
    Item("fixed_chord", "安定板コード長", "-", "m"),
    Item("shear_center_ratio", "せん断中心", "e"),
    Item("hinge_to_shear_center", "後端－せん断中心", "-", "m"),
    Item("ix", "断面二次モーメント", "Ix", "mm^4"),
    Item("torsion_constant", "ねじれ定数", "J", "mm^4"),
    Item("perimeter", "周長", "-", "m"),
    Item("area", "断面積", "A", "m^2"),
    Item("enclosed_area", "囲む面積", "Am", "m^2"),
)

TAIL = Page(
    "尾翼(平面形)",
    "尾翼の平面形と空力",
    notes=(
        "位置は、水平尾翼は中心から、垂直尾翼は下端から測ります。翼型は「水平尾翼翼型」「垂直尾翼翼型」の係数を使います。",
        "飛行条件と取り付け角は「全機計算」の値を使います。",
    ),
    blocks=(
        Form("tail", "水平尾翼", _SURFACE, 6, 2),
        Grid("tail_sections", "水平尾翼の断面（片翼）", _SECTIONS, 14, 2, 8),
        Form("tail_result", "水平尾翼の結果", _SURFACE_RESULT, 6, 7, output=True),
        Form("fin", "垂直尾翼", _SURFACE, 6, 12),
        Grid("fin_sections", "垂直尾翼の断面", _SECTIONS, 14, 12, 8),
        Form("fin_result", "垂直尾翼の結果", _SURFACE_RESULT, 6, 17, output=True),
        Form("rudder", "ラダー（D-BOX）", _RUDDER, 28, 12),
        Grid("dbox", "垂直尾翼のD-BOX断面", _DBOX, 28, 17, 200, output=True),
    ),
    buttons=(
        Button("尾翼計算", "run_tail", 2, 7),
        Button("D-BOX計算", "run_dbox", 2, 9),
    ),
)

# ---------------------------------------------------------------- 全機解析

_POLAR = (
    Item("angle", "角度", "α, β", "deg"),
    Item("cl", "揚力係数", "CL"),
    Item("cdi", "誘導抗力係数", "CDi"),
    Item("cdp", "有害抗力係数", "CDp"),
    Item("cd", "抗力係数", "CD"),
    Item("cm", "モーメント係数", "Cm"),
    Item("lift_drag", "揚抗比", "L/D"),
)
_TRIM = (
    Item("height", "高度", "hE", "m"),
    Item("alpha", "迎角", "α", "deg"),
    Item("airspeed", "速度", "V", "m/s"),
    Item("cl", "揚力係数", "CL"),
    Item("cd", "抗力係数", "CD"),
    Item("lift_drag", "揚抗比", "L/D"),
    Item("path_angle", "経路角", "γ", "deg"),
    Item("horizontal_speed", "水平速度", "u", "m/s"),
    Item("vertical_speed", "上下速度", "w", "m/s"),
    Item("elevator", "舵角", "δe", "deg"),
    Item("cg_shift", "重心移動", "dh"),
)
_RANGE = lambda first, last, step: (  # noqa: E731
    Item("first", "最小", "-", "deg", default=first),
    Item("last", "最大", "-", "deg", default=last),
    Item("step", "刻み", "-", "deg", default=step),
)
_GROUND = (
    Item("height", "高度", "hE", "m"),
    Item("cl", "揚力係数", "CL"),
    Item("cdi", "誘導抗力係数", "CDi"),
    Item("cd", "抗力係数", "CD"),
    Item("cl_ratio", "揚力係数の比", "CL/CL∞"),
    Item("cdi_ratio", "誘導抗力係数の比", "CDi/CDi∞"),
)

ANALYSIS = Page(
    "全機解析",
    "全機解析",
    notes=(
        "「全機計算」の飛行条件をもとに、角度や高度を変えて繰り返し計算します。",
        "シミュレータ用の出力は Outputs フォルダに保存します。NLFS用は約3万条件を計算するため、1〜数分かかります。",
    ),
    blocks=(
        Form(
            "settings",
            "計算方法",
            (
                Item(
                    "sweep_method",
                    "迎角解析の主翼",
                    choices=("非線形", "線形"),
                    default="非線形",
                ),
                Item(
                    "trim_method",
                    "ポーラーの主翼",
                    choices=("非線形", "線形"),
                    default="線形",
                ),
                Item(
                    "control",
                    "つり合わせ方",
                    choices=("重心移動", "エレベータ"),
                    default="重心移動",
                ),
                Item("headwind", "向かい風", "-", "m/s", default=0.0),
                Item("updraft", "上昇風", "-", "m/s", default=0.0),
            ),
            6,
            2,
        ),
        Form("alpha", "迎角の範囲", _RANGE(-10.0, 20.0, 1.0), 15, 2),
        Form("beta", "横滑り角の範囲", _RANGE(-10.0, 10.0, 1.0), 22, 2),
        Form("trim_alpha", "つり合い計算の迎角", _RANGE(-2.0, 10.0, 0.5), 29, 2),
        Form(
            "best",
            "最も遠くまで滑空できる点",
            (
                Item("alpha", "迎角", "α", "deg"),
                Item("airspeed", "速度", "V", "m/s"),
                Item("path_angle", "対地経路角", "γopt", "deg"),
            ),
            36,
            2,
            output=True,
        ),
        Form(
            "simulator",
            "シミュレータ用の入力",
            (
                Item("name", "機体名", text=True, default="QX-26"),
                Item("cg_x", "重心位置", "Xcg", "m"),
                Item("cg_y", "重心位置", "Ycg", "m", default=0.0),
                Item("pilot_neutral", "パイロット重心（前方が正）", "-", "m"),
            ),
            43,
            2,
        ),
        Grid("plane", "全機の迎角解析", _POLAR, 6, 7, 61, output=True),
        Grid("trim", "つり合い飛行のポーラー", _TRIM, 6, 15, 61, output=True),
        Grid("ground", "地面効果", _GROUND, 6, 27, 40, output=True),
        Grid("tail", "水平尾翼の迎角解析", _POLAR, 6, 34, 61, output=True),
        Grid("fin", "垂直尾翼の横滑り角解析", _POLAR, 6, 42, 61, output=True),
        Grid("wing_beta", "主翼の横滑り角解析", _POLAR, 6, 50, 61, output=True),
        Grid("trim_by_height", "高度別のポーラー", _TRIM, 6, 58, 610, output=True),
    ),
    buttons=(
        Button("迎角解析", "run_plane_sweep", 2, 7),
        Button("翼ごとの解析", "run_surface_sweeps", 2, 9),
        Button("地面効果", "run_ground_effect", 2, 11),
        Button("ポーラー解析", "run_trim_polar", 2, 15),
        Button("高度別ポーラー", "run_trim_by_height", 2, 17),
        Button("シム用出力", "export_simulator", 2, 20),
        Button("NLFS用出力", "export_plane_file", 2, 22),
    ),
    charts=(
        Chart("CL－α（全機）", "plane", "angle", ("cl",), 73, 7),
        Chart("揚抗比－α（全機）", "plane", "angle", ("lift_drag",), 73, 15),
        Chart("上下速度－水平速度", "trim", "horizontal_speed", ("vertical_speed",), 73, 23),
        Chart("地面効果", "ground", "height", ("cl_ratio", "cdi_ratio"), 73, 31),
    ),
)

# ---------------------------------------------------------------- 重心・慣性

_PART = (
    Item("name", "部品", text=True),
    Item("mass", "重量", "M", "kg"),
    Item("x", "重心位置（後方）", "Xcg", "m"),
    Item("y", "重心位置（右）", "Ycg", "m"),
    Item("z", "重心位置（上方）", "Zcg", "m"),
    Item("ixx", "慣性モーメント", "Ixx", "kg・m^2"),
    Item("iyy", "慣性モーメント", "Iyy", "kg・m^2"),
    Item("izz", "慣性モーメント", "Izz", "kg・m^2"),
    Item("ixy", "慣性乗積", "Ixy", "kg・m^2"),
    Item("iyz", "慣性乗積", "Iyz", "kg・m^2"),
    Item("ixz", "慣性乗積", "Ixz", "kg・m^2"),
)

MASS = Page(
    "重心・慣性",
    "全機の重心と慣性モーメント",
    notes=(
        "部品ごとの重量・重心と、その部品の重心まわりの慣性モーメントから、機体全体の値を求めます。",
        "原点は主翼の桁の中心です。パイロットも1つの部品として入れてください。",
    ),
    blocks=(
        Grid("parts", "部品", _PART, 6, 2, 30),
        Form("total", "全機", _PART[1:], 6, 14, output=True),
    ),
    buttons=(Button("重心・慣性計算", "run_mass_properties", 2, 7),),
)

# ---------------------------------------------------------------- 積層構成

_MATERIAL = (
    Item("e_l", "ヤング率（繊維方向）", "EL", "GPa"),
    Item("e_t", "ヤング率（直交方向）", "ET", "GPa"),
    Item("g_lt", "せん断弾性率", "GLT", "GPa"),
    Item("nu_l", "ポアソン比", "νL"),
    Item("nu_t", "ポアソン比", "νT"),
    Item("strength_l_tension", "引張強度（繊維）", "FLt", "GPa"),
    Item("strength_l_compression", "圧縮強度（繊維）", "FLc", "GPa"),
    Item("strength_t_tension", "引張強度（直交）", "FTt", "GPa"),
    Item("strength_t_compression", "圧縮強度（直交）", "FTc", "GPa"),
    Item("strength_shear", "せん断強度", "FLT", "GPa"),
    Item("thickness", "1枚の厚さ", "t", "mm"),
)

LAMINATE = Page(
    "積層構成",
    "積層構成と桁の強度",
    notes=(
        "1行が1本の桁です。積層角は桁の軸方向から測り、内側の層から順に入れます。圧縮強度は負の値で入れます。",
        "破断合応力は、軸方向に圧縮したとき、どの層も壊れない最大の値です。",
    ),
    blocks=(
        Grid(
            "result",
            "結果",
            (
                Item("name", "部材", text=True),
                Item("count", "積層数", "n", "枚"),
                Item("thickness", "全体の厚さ", "t", "mm"),
                Item("ex", "相当弾性係数", "Ex", "GPa"),
                Item("gxy", "相当せん断弾性係数", "Gxy", "GPa"),
                Item("strength", "破断合応力", "Nx", "N/mm"),
            ),
            6,
            2,
            12,
            output=True,
        ),
        Grid(
            "material",
            "材料",
            (
                Item("name", "部材", text=True),
                *_MATERIAL,
                Item("digits", "強度計算の有効桁数", "-", "桁", default=5),
            ),
            6,
            9,
            12,
        ),
        Grid(
            "plies",
            "積層角",
            (
                Item("name", "部材", text=True),
                *(
                    Item(f"ply{i}", f"{i}層目", "θ", "deg", optional=True)
                    for i in range(1, PLIES + 1)
                ),
            ),
            24,
            2,
            12,
        ),
    ),
    buttons=(Button("積層計算", "run_laminates", 2, 5),),
)

# ---------------------------------------------------------------- 胴体

_POINT = (
    Item("name", "接合点", text=True),
    Item("x", "位置（後方）", "x", "m"),
    Item("y", "位置（左右）", "y", "m"),
    Item("z", "位置（上方）", "z", "m"),
)
_TUBE = (
    Item("name", "部材", text=True),
    Item("laminate", "積層構成", text=True),
    Item("inner_major", "前端の内径（長軸）", "2bi", "mm"),
    Item("axis_ratio", "短軸/長軸", "-", "-", default=1.0),
    Item("taper", "テーパー比", "λ", "mm/m"),
    Item("plies", "積層数", "n", "枚"),
    Item("plies_all_round", "全周の積層数", "-", "枚"),
)
_FUSELAGE = (
    Item("joint_rear_taper", "胴接後部のテーパー比", "λ", "mm/m", default=0.0),
    Item("ply_thickness", "1枚の厚さ", "t", "mm", default=0.147),
    Item("torsion_thickness", "ねじれ定数の板厚", "t", "mm"),
    Item("spacing", "計算間隔", "Δx", "m", default=0.05),
    Item("density", "CFRPの密度", "ρ", "kg/m^3", default=1500.0),
    Item("overlap", "重なりしろ係数", "-", "-", default=1.0),
    Item("joint_count", "接合点の数", "-", "か所"),
    Item("joint_mass", "強化積層", "-", "kg/か所"),
)
_FUSELAGE_STATION = (
    Item("x", "位置", "x", "m"),
    Item("y", "左右", "y", "m"),
    Item("z", "上方", "z", "m"),
    Item("outer_major", "長軸外半径", "bo", "mm"),
    Item("outer_minor", "短軸外半径", "ao", "mm"),
    Item("inner_major", "長軸内半径", "bi", "mm"),
    Item("inner_minor", "短軸内半径", "ai", "mm"),
    Item("bending_stiffness", "曲げ剛性", "EI", "N・m^2"),
    Item("torsional_stiffness", "ねじり剛性", "GJ", "N・m^2"),
    Item("station_mass", "区間の重量", "-", "kg"),
)
_FUSELAGE_TOTAL = (
    Item("pipe_mass", "横桁", "-", "kg"),
    Item("tee_mass", "上桁", "-", "kg"),
    Item("joint_mass", "胴接", "-", "kg"),
    Item("body_mass", "胴体桁", "-", "kg"),
    Item("connection_mass", "胴体接合の合計", "-", "kg"),
    Item("total_mass", "合計", "M", "kg"),
    Item("cg_x", "重心位置", "Xcg", "m"),
    Item("cg_z", "重心位置（上方が正）", "Zcg", "m"),
    Item("ixx", "慣性モーメント", "Ixx", "kg・m^2"),
    Item("iyy", "慣性モーメント", "Iyy", "kg・m^2"),
    Item("izz", "慣性モーメント", "Izz", "kg・m^2"),
    Item("ixz", "慣性乗積", "Ixz", "kg・m^2"),
)
_STRENGTH_RESULT = (
    Item("section_modulus", "断面係数", "Z", "mm^3"),
    Item("bending_stiffness", "曲げ剛性", "EI", "N・m^2"),
    Item("torsional_stiffness", "ねじり剛性", "GJ", "N・m^2"),
    Item("margin", "安全余裕（負なら壊れる）", "MS"),
)

FUSELAGE = Page(
    "胴体構造",
    "胴体の構造・重量・強度",
    notes=(
        "弾性係数は「積層構成」の同じ名前の部材から取ります。先に積層構成を入れてください。",
        "接合点は、0番桁、横桁の後端（T字）、胴体太端、胴接細端、胴体細端の順です。",
    ),
    blocks=(
        Grid("points", "接合点", _POINT, 6, 2, 5),
        Grid("tubes", "部材（横桁・上桁・胴接・胴体桁の順）", _TUBE, 16, 2, 4),
        Form("settings", "共通の値", _FUSELAGE, 25, 2),
        Form("total", "重量・重心・慣性", _FUSELAGE_TOTAL, 6, 10, output=True),
        Form(
            "end",
            "胴体太端の曲げ強度",
            (
                Item("outer", "外径", "D", "mm"),
                Item("inner", "内径", "d", "mm"),
                Item("bending", "曲げモーメント", "M", "N・m"),
                Item("safety", "安全率", "-", default=1.5),
                Item("counted", "剛性に数える層数", "-", "枚", optional=True),
            ),
            22,
            10,
        ),
        Form("end_result", "胴体太端の結果", _STRENGTH_RESULT, 31, 10, output=True),
        Form(
            "tee",
            "上桁のねじり強度",
            (
                Item("outer", "外径", "D", "mm"),
                Item("inner", "内径", "d", "mm"),
                Item("torque", "ねじりモーメント", "T", "N・m"),
                Item("safety", "安全率", "-", default=1.5),
            ),
            6,
            15,
        ),
        Form("tee_result", "上桁の結果", _STRENGTH_RESULT, 14, 15, output=True),
        Form(
            "calibration",
            "密度の校正（実測した桁）",
            (
                Item("thick_vertical", "太端内径（縦軸）", "-", "mm"),
                Item("thick_horizontal", "太端内径（横軸）", "-", "mm"),
                Item("thin_vertical", "細端内径（縦軸）", "-", "mm"),
                Item("thin_horizontal", "細端内径（横軸）", "-", "mm"),
                Item("length", "長さ", "L", "mm"),
                Item("plies_all_round", "全周の積層数", "-", "枚"),
                Item("plies_band", "オビの積層数", "-", "枚"),
                Item("measured_mass", "実測重量（平均）", "-", "kg"),
            ),
            22,
            15,
        ),
        Form(
            "calibration_result",
            "校正の結果",
            (
                Item("estimated_mass", "推算重量", "-", "kg"),
                Item("density", "実測に合う密度", "ρ", "kg/m^3"),
            ),
            34,
            15,
            output=True,
        ),
        Grid("stations", "断面ごとの値", _FUSELAGE_STATION, 6, 20, 120, output=True),
    ),
    buttons=(
        Button("胴体計算", "run_fuselage", 2, 10),
        Button("強度計算", "run_fuselage_strength", 2, 12),
        Button("密度の校正", "run_density_calibration", 2, 15),
    ),
    charts=(
        Chart("曲げ剛性 EI", "stations", "x", ("bending_stiffness",), 40, 2),
    ),
)

# ---------------------------------------------------------------- カウル

COWL = Page(
    "カウル",
    "カウルのフレーム",
    notes=(
        "側面と上面の翼型は Airfoil フォルダのファイル名で指定します。座標は、主翼の桁の中心を原点に、x 後方、y 右翼側、z 上方が正です。前縁が桁より前なら X0 は負にします。",
        "Fusion 360用のフレーム座標（1枚1ファイル、単位 cm）は Outputs フォルダに保存します。",
    ),
    blocks=(
        Form(
            "input",
            "カウル",
            (
                Item("side", "側面翼型", text=True),
                Item("top", "上面翼型", text=True),
                Item("chord", "全長", "chord", "m"),
                Item("x", "前縁位置", "X0", "m"),
                Item("y", "前縁位置", "Y0", "m", default=0.0),
                Item("z", "前縁位置", "Z0", "m"),
                Item("incidence", "取り付け角", "α", "deg", default=0.0),
                Item("frame_count", "フレーム数の目安", "-", "枚", default=73),
                Item("divisions", "1/4周の分割数", "-", default=90),
            ),
            6,
            2,
        ),
        Form(
            "result",
            "結果",
            (
                Item("frame_count", "フレーム数", "-", "枚"),
                Item("max_area", "最大断面積", "S", "m^2"),
                Item("volume", "体積", "Δ", "m^3"),
                Item("wetted_area", "濡れ面積", "Swet", "m^2"),
            ),
            19,
            2,
            output=True,
        ),
        Grid(
            "frames",
            "フレームの大きさ",
            (
                Item("number", "番号", "-", "-"),
                Item("x", "位置", "x", "m"),
                Item("half_width", "半幅", "y", "m"),
                Item("upper", "上端", "z", "m"),
                Item("lower", "下端", "z", "m"),
            ),
            6,
            7,
            150,
            output=True,
        ),
    ),
    buttons=(Button("フレーム計算・出力", "run_cowl", 2, 5),),
    charts=(
        Chart("上端と下端", "frames", "x", ("upper", "lower"), 6, 13),
        Chart("半幅", "frames", "x", ("half_width",), 25, 13),
    ),
)

# ---------------------------------------------------------------- マンドレル

_RADII = (
    Item("x1", "基準1の位置", "x", "mm"),
    Item("vertical1", "基準1の太さ（縦軸）", "-", "mm"),
    Item("horizontal1", "基準1の太さ（横軸）", "-", "mm"),
    Item("x2", "基準2の位置", "x", "mm"),
    Item("vertical2", "基準2の太さ（縦軸）", "-", "mm"),
    Item("horizontal2", "基準2の太さ（横軸）", "-", "mm"),
)
_MANDREL_ROW = (
    Item("start", "太端の位置", "x", "mm"),
    Item("end", "細端の位置", "x", "mm"),
    Item("thick_vertical", "太端（縦軸）", "-", "mm"),
    Item("thick_horizontal", "太端（横軸）", "-", "mm"),
    Item("thin_vertical", "細端（縦軸）", "-", "mm"),
    Item("thin_horizontal", "細端（横軸）", "-", "mm"),
)

MANDREL = Page(
    "マンドレル",
    "マンドレルの寸法",
    notes=(
        "位置は0番桁の中心から測ります。太さは、移植元のシートと同じ値（内径として書かれた数値）を入れます。",
        "CSVは、楕円を切るGコード作成ツールの形式で Outputs フォルダに保存します。",
    ),
    blocks=(
        Form(
            "name",
            "名前",
            (
                Item("project", "機体名", text=True, default="QX-26"),
                Item("spar", "桁名", text=True, default="胴体"),
            ),
            6,
            2,
        ),
        Form("taper", "太さの基準", _RADII, 12, 2),
        Form(
            "ends",
            "桁の両端",
            (
                Item("thick", "桁の太端", "x", "mm"),
                Item("thin", "桁の細端", "x", "mm"),
                Item("trim_thick", "切り落とし（太端）", "-", "mm"),
                Item("trim_thin", "切り落とし（細端）", "-", "mm"),
                Item("margin_thick", "マンドレル余裕（太端）", "-", "mm"),
                Item("margin_thin", "マンドレル余裕（細端）", "-", "mm"),
            ),
            22,
            2,
        ),
        Form(
            "hot_wire",
            "NC熱線",
            (
                Item("length", "マンドレル長さ", "-", "mm", default=750.0),
                Item("tenon", "ほぞ長さ", "-", "mm", default=0.0),
            ),
            32,
            2,
        ),
        Form(
            "bow",
            "弓熱線",
            (
                Item("length", "マンドレル長さ", "-", "mm", default=450.0),
                Item("tenon", "ほぞ長さ", "-", "mm", default=40.0),
            ),
            38,
            2,
        ),
        Grid(
            "stations",
            "端の位置と太さ",
            (
                Item("name", "場所", text=True),
                Item("x", "位置", "x", "mm"),
                Item("vertical", "縦軸", "-", "mm"),
                Item("horizontal", "横軸", "-", "mm"),
            ),
            6,
            7,
            6,
            output=True,
        ),
        Grid("hot_wire_table", "NC熱線用", _MANDREL_ROW, 6, 12, 30, output=True),
        Grid("bow_table", "弓熱線用", _MANDREL_ROW, 6, 19, 30, output=True),
    ),
    buttons=(
        Button("マンドレル計算", "run_mandrel", 2, 7),
        Button("CSV出力", "export_mandrel", 2, 9),
    ),
)

# ---------------------------------------------------------------- プリプレグ

PREPREG = Page(
    "プリプレグ型紙",
    "プリプレグの幅と切り出し線",
    notes=(
        "内側の層から順に入れます。オビ（上下面だけの補強層）には「オビ」、全周の層には「全周」を選びます。",
        "切り出し線は、積層角ごとに1ファイルずつ Outputs フォルダに保存します（単位 mm）。",
    ),
    blocks=(
        Form(
            "input",
            "桁とシート",
            (
                Item("spar", "桁名", text=True, default="1番"),
                Item("length", "桁の長さ", "L", "mm"),
                Item("root_minor", "根元の半径（短半軸）", "a", "mm"),
                Item("root_major", "根元の半径（長半軸）", "b", "mm"),
                Item("tip_minor", "先の半径（短半軸）", "a", "mm"),
                Item("tip_major", "先の半径（長半軸）", "b", "mm"),
                Item("thickness", "1枚の厚さ", "t", "mm", default=0.147),
                Item("overlap_axial", "重ねしろ（軸方向）", "-", "mm", default=10.0),
                Item("overlap_around", "重ねしろ（周方向）", "-", "mm", default=10.0),
                Item("sheet_width", "シート幅", "-", "mm", default=1000.0),
            ),
            6,
            2,
        ),
        Grid(
            "plies",
            "積層",
            (
                Item("angle", "積層角", "θ", "deg"),
                Item("kind", "種類", choices=("全周", "オビ"), default="全周"),
                Item("pieces_around", "周方向の分割数", "-", "-"),
                Item(
                    "pieces_along", "軸方向の分割数（空欄なら自動）", "-", "-", optional=True
                ),
            ),
            6,
            7,
            PLIES,
        ),
        Grid(
            "widths",
            "周長と幅",
            (
                Item("perimeter_root", "根元の周長", "-", "mm"),
                Item("perimeter_tip", "先の周長", "-", "mm"),
                Item("width_root", "根元の幅", "-", "mm"),
                Item("width_tip", "先の幅", "-", "mm"),
            ),
            6,
            12,
            PLIES,
            output=True,
        ),
    ),
    buttons=(
        Button("幅の計算", "run_prepreg", 2, 7),
        Button("切り出し線の出力", "export_prepreg", 2, 9),
    ),
)

# ---------------------------------------------------------------- 外部出力

EXPORT = Page(
    "外部出力",
    "XFLR5・Fusion 360への出力",
    notes=(
        "ファイルは Outputs フォルダに保存します。機体の形は、主翼と尾翼のシートから取ります。",
    ),
    blocks=(
        Form(
            "settings",
            "出力の設定",
            (
                Item("name", "名前", text=True, default="QX-26"),
                Item("chord_panels", "XFLR5のコード方向分割数", "-", default=10),
                Item("span_panels", "XFLR5の翼幅方向分割数", "-", "1/区間", default=10),
                Item("tail_height", "水平尾翼の高さ", "-", "m"),
                Item("point_step", "Fusion用座標の間引き", "-", "点おき", default=5),
            ),
            6,
            2,
        ),
        Grid(
            "files",
            "最後に出力したファイル",
            (
                Item("kind", "種類", text=True),
                Item("folder", "場所", text=True),
                Item("count", "ファイル数", "-", "個"),
            ),
            6,
            7,
            5,
            output=True,
        ),
    ),
    buttons=(
        Button("XFLR5出力", "export_xflr5", 2, 7),
        Button("Fusion出力", "export_fusion", 2, 9),
    ),
)

# ---------------------------------------------------------------- 三面図

DRAWING = Page(
    "三面図出力",
    "三面図の出力",
    notes=(
        "形と諸元は、主翼・主翼(桁)・尾翼・胴体構造・カウル・全機計算の各シートから取ります。先に「全機計算」まで済ませてください。",
        "このシートには、計算で決まらない寸法と、図面に書く文字だけを入れます。DXFとPDFは Outputs フォルダに保存します。",
    ),
    blocks=(
        Form(
            "titles",
            "表題",
            (
                Item("name", "機体名", text=True, default="QX-26"),
                Item("team", "チーム名", text=True, optional=True),
                Item("pilot", "パイロット", text=True, optional=True),
                Item("leader", "設計責任者", text=True, optional=True),
                Item("aerodynamics", "設計責任者（空力）", text=True, optional=True),
                Item("structure", "設計責任者（構造）", text=True, optional=True),
                Item("representative", "代表", text=True, optional=True),
                Item("load", "構造強度", text=True, default="3G以上"),
                Item("wing_foil", "主翼翼型", text=True, default="オリジナル翼型"),
                Item(
                    "control",
                    "操縦方法",
                    text=True,
                    default="ラダー(舵面式)・エレベーター・体重移動",
                ),
            ),
            6,
            2,
        ),
        Form(
            "shape",
            "計算で決まらない寸法",
            (
                Item("scale", "尺度（1/n）", "n", default=25.0),
                Item("center_width", "主翼中央のフィレットの幅", "-", "m", default=1.5),
                Item("leg_y", "補助脚の左右位置", "-", "m", default=0.5),
                Item("leg_length", "補助脚の長さ（桁から）", "-", "m", default=0.89),
                Item("leg_angle", "補助脚の角度（胴体の後方から）", "-", "deg", default=80.0),
                Item("leg_diameter", "補助脚の外径", "-", "mm", default=50.0),
                Item("tail_tip_width", "水平尾翼の翼端材の幅", "-", "m", default=0.08),
                Item("tail_spar_diameter", "水平尾翼桁の外径", "-", "mm", default=35.0),
                Item("elevator_range", "水平尾翼の舵角（±）", "-", "deg", default=10.0),
                Item("rudder_range", "ラダーの舵角（±）", "-", "deg", default=15.0),
                Item(
                    "pole_end",
                    "尾端パイプの後端（桁から後方。なければ空欄）",
                    "-",
                    "m",
                    optional=True,
                ),
                Item("pole_diameter", "尾端パイプの外径", "-", "mm", default=35.0),
            ),
            20,
            2,
        ),
        Grid(
            "parts",
            "部品表",
            (
                Item("number", "番号", "-", "-"),
                Item("name", "名称", text=True),
                Item("material", "材料", text=True),
            ),
            6,
            7,
            25,
        ),
    ),
    buttons=(Button("三面図出力", "export_three_view", 2, 5),),
)

# 部品表の初期値。番号は図の引き出し線にも使う
DRAWING_PARTS = tuple(
    {"number": i, "name": name, "material": material}
    for i, (name, material) in enumerate(
        (
            ("桁", "CFRPパイプ"),
            ("縦通材", "ヒノキ"),
            ("エンドリブ補強材", "CFRP板"),
            ("リブ", "スタイロフォーム"),
            ("翼後縁材", "CFRP板"),
            ("翼後縁補強材", "発泡ウレタン"),
            ("翼後縁被覆材", "ポリプロピレンテープ"),
            ("翼外皮", "ポリプロピレンフィルム"),
            ("翼前縁部外皮", "エスレンシート"),
            ("リブ補強材", "CFRP板"),
            ("カウル外皮", "発泡スチロール"),
            ("キャノピ", "ペットエース"),
            ("コックピット補強材", "アルミパイプ"),
            ("コックピット緩衝材", "スタイロフォーム"),
            ("補助脚", "CFRPパイプ"),
            ("垂直安定板", "CFRP"),
            ("ラダー舵面", "発泡スチロール"),
            ("主翼ウィングレット", "発泡スチロール"),
            ("尾翼ウィングレット", "発泡スチロール"),
        ),
        start=1,
    )
)

PAGES = (
    AIRCRAFT,
    ANALYSIS,
    TAIL,
    MASS,
    LAMINATE,
    FUSELAGE,
    COWL,
    MANDREL,
    PREPREG,
    EXPORT,
    DRAWING,
)
