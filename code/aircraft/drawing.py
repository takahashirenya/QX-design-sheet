"""機体の寸法から三面図（A0横）を描き、DXFとPDFに保存する。

機体の座標は x 後方、y 右翼側、z 上方が正で、原点は主翼の桁の中心、単位は [m]。
図面の1単位は実物の1 mm で、尺度は印刷するときに掛ける。用紙の上での位置と文字の
大きさは、印刷したときの [mm] で書き、`Sheet.at` で図面の座標に直す。

3つの図の向き（手本の三面図と同じ）
- 平面図: 機首が下、右翼が右
- 正面図: 上方が上、右翼が右。平面図の真下に置く
- 側面図: 機首が下、上方が左。平面図と同じ高さに置く
右翼は、側面図と重なる手前で切って描く。
"""

import math
from dataclasses import dataclass, replace
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf.addons.importer import Importer
from ezdxf.enums import TextEntityAlignment as Align

PAPER = (1189.0, 841.0)  # A0横 [mm]
FRAME = (8.0, 8.0, 1181.0, 833.0)  # 図枠（左、下、右、上）
STYLE = "三面図"
FONT = "msgothic.ttc"
# PDFで日本語を描くためのフォント。先にあるものを使う
PDF_FONTS = (FONT, "YuGothM.ttc", "meiryo.ttc", "ipag.ttf", "NotoSansCJK-Regular.ttc")
CIRCLED = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"

# 用紙の上での位置 [mm]
LEFT_TIP = 65.8  # 左翼端
PLAN_Y = 384.2  # 平面図の桁の高さ
FRONT_Y = 200.0  # 正面図の桁の高さ
SIDE_X = 1104.0  # 側面図の桁の位置
CUT_X = 975.0  # 右翼を切る位置
SPEC_TABLE = (17.0, 443.0)  # 主要諸元の左下
FOIL_BOX = (688.0, 496.0, 966.0, 551.0)
PARTS_TABLE = (980.0, 8.0)  # 部品表の左下
FIXED_BOXES_TOP = 132.0  # 固定図の上端。寸法線はこれより上に置く

DIM_TEXT = 7.0
NOTE_TEXT = 7.0


@dataclass(frozen=True)
class WingShape:
    """片翼のリブごとの寸法。配列は翼根から翼端の順 [m]。"""

    y: np.ndarray
    z: np.ndarray  # たわむ前
    leading_edge: np.ndarray  # 桁から前縁まで（前方が正）
    trailing_edge: np.ndarray  # 桁から後縁まで（後方なら負）
    thickness: np.ndarray  # 翼厚 [m]
    half_rib: np.ndarray  # 前縁からプランク後端までの短いリブか
    plank: float  # プランク後端の位置。前縁からの割合 [-]
    stations: tuple  # 寸法を入れる位置。テーパーの変わり目の y [m]
    fold: tuple  # (上反角が付く位置 y [m], 上反角 [deg])。上反角がなければ None
    ribs_end: float  # リブを描く範囲。これより外は翼端材 [m]
    deflected: np.ndarray  # 定常飛行時の (点, yz) [m]


@dataclass(frozen=True)
class SparTube:
    """主翼の桁1本。位置は桁に沿って測る [m]。外径は [mm]。"""

    start: float
    end: float
    outer_start: float
    outer_end: float


@dataclass(frozen=True)
class TailShape:
    """水平尾翼（片側）か垂直尾翼。position は翼幅方向の位置 [m]。"""

    position: np.ndarray
    leading_edge: np.ndarray
    trailing_edge: np.ndarray
    arm: float  # 主翼の桁から尾翼の桁まで [m]
    height: float  # 水平尾翼の高さ、または垂直尾翼の下端の高さ [m]
    foil: np.ndarray  # 翼型の座標 (点, xz)。コード長1
    control: tuple = ()  # 舵面のコード比。水平尾翼は全可動なので空


@dataclass(frozen=True)
class Body:
    """胴体の桁。計算点ごとの中心 [m] と外半径 [m]。x は後方が正。"""

    x: np.ndarray
    half_width: np.ndarray  # 左右の桁の、中心からの距離
    z: np.ndarray
    radius_z: np.ndarray
    radius_y: np.ndarray
    main_start: float  # 胴体桁の太端 [m]


@dataclass(frozen=True)
class CowlShape:
    """カウルのフレーム。x の順に並べる [m]。"""

    x: np.ndarray
    half_width: np.ndarray
    upper: np.ndarray
    lower: np.ndarray
    section: np.ndarray  # 最も大きい断面の (点, yz)。右半分


@dataclass(frozen=True)
class Details:
    """設計計算では決まらない部分の寸法。"""

    center_width: float  # 主翼中央のフィレットの幅 [m]
    leg_y: float  # 補助脚の左右位置 [m]
    leg_length: float  # [m]
    leg_angle: float  # 胴体の後ろ向きから下へ測った、補助脚の角度 [deg]
    leg_diameter: float  # [mm]
    tail_tip_width: float  # 水平尾翼の翼端材の幅 [m]
    tail_spar_diameter: float  # [mm]
    elevator_range: float  # [deg]
    rudder_range: float  # [deg]
    pole_end: float | None = None  # 尾端パイプの後端の位置 [m]
    pole_diameter: float = 35.0  # [mm]


@dataclass(frozen=True)
class Aircraft:
    wing: WingShape
    spars: tuple
    tail: TailShape
    fin: TailShape
    details: Details
    root_section: np.ndarray  # 翼根・翼端材の付け根・翼端の断面 (点, xz) [m]
    end_section: np.ndarray
    tip_section: np.ndarray
    body: Body | None = None
    cowl: CowlShape | None = None


@dataclass(frozen=True)
class Labels:
    """図面に書く文字。"""

    name: str
    team: str
    people: tuple  # (役割, 名前)
    specs: tuple  # (左列の (項目, 値) の並び, 右列の並び)
    control: str  # 操縦方法
    foils: tuple  # (見出し, 翼型名, 座標 (点, xz))
    parts: tuple  # (番号, 名称, 材料)


def overall_length(aircraft):
    """全長 [m]。カウルの先端から、尾翼・胴体・尾端パイプの後端まで。"""
    wing, tail, fin = aircraft.wing, aircraft.tail, aircraft.fin
    front = [-wing.leading_edge.max()]
    rear = [
        -wing.trailing_edge.min(),
        tail.arm - tail.trailing_edge.min(),
        fin.arm - fin.trailing_edge.min(),
    ]
    if aircraft.cowl:
        front.append(aircraft.cowl.x.min())
        rear.append(aircraft.cowl.x.max())
    if aircraft.body:
        rear.append(aircraft.body.x.max())
    if aircraft.details.pole_end is not None:
        rear.append(aircraft.details.pole_end)
    return min(front), max(rear)


# ---------------------------------------------------------------- 用紙


class Sheet:
    """図面の座標で線と文字と寸法を描く。"""

    LAYERS = ("図枠", "外形", "リブ", "桁", "中心線", "カウル", "寸法", "注記", "諸元", "部品表")

    def __init__(self, scale):
        self.scale = scale
        self.doc = ezdxf.new("R2018", setup=("linetypes",), units=4)
        self.doc.header["$LTSCALE"] = 5.0 * scale
        self.doc.styles.add(STYLE, font=FONT)
        for name in self.LAYERS:
            self.doc.layers.add(name, lineweight=13)
        style = self.doc.dimstyles.add(STYLE)
        style.dxf.update(
            {
                "dimscale": scale,
                "dimtxt": DIM_TEXT,
                "dimasz": 5.0,
                "dimexe": 1.25,
                "dimexo": 1.0,
                "dimgap": 1.0,
                "dimdec": 0,
                "dimadec": 1,
                "dimtad": 1,
                "dimtih": 0,
                "dimtoh": 0,
                "dimzin": 8,
                "dimazin": 2,
                "dimtxsty": STYLE,
            }
        )
        self.space = self.doc.modelspace()

    def at(self, x, y):
        """用紙の位置 [mm] を図面の座標にする。"""
        return np.array([x, y]) * self.scale

    def line(self, points, layer, linetype="Continuous", close=False):
        self.space.add_lwpolyline(
            [tuple(map(float, p)) for p in points],
            close=close,
            dxfattribs={"layer": layer, "linetype": linetype},
        )

    def text(self, value, position, height, layer="注記", align=Align.LEFT, rotation=0.0):
        """height は印刷したときの文字の高さ [mm]。"""
        self.space.add_text(
            value,
            height=height * self.scale,
            rotation=rotation,
            dxfattribs={"layer": layer, "style": STYLE},
        ).set_placement(tuple(map(float, position)), align=align)

    def note(self, value, tip, position, height=NOTE_TEXT):
        """引き出し線を付けた文字。position は文字の左下。"""
        tip, position = np.asarray(tip, float), np.asarray(position, float)
        width = text_width(value) * height * self.scale
        left = tip[0] > position[0] + 0.5 * width
        gap = self.scale  # 文字と線の間は 1 mm
        end = position + np.array([width + gap if left else -gap, 0.5 * height * self.scale])
        self.line([tip, end], "注記")
        self.text(value, position, height)

    def dimension(self, start, end, base, angle=0.0, text="<>", **options):
        """angle の向きに測る寸法。寸法線は base を通る。"""
        self.space.add_linear_dim(
            base=tuple(map(float, base)),
            p1=tuple(map(float, start)),
            p2=tuple(map(float, end)),
            angle=angle,
            text=text,
            dimstyle=STYLE,
            dxfattribs={"layer": "寸法"},
            **options,
        ).render()

    def angle(self, center, radius, start, end, text="<>"):
        """start から end まで反時計回りの角度 [deg]。"""
        self.space.add_angular_dim_cra(
            center=tuple(map(float, center)),
            radius=radius,
            start_angle=start,
            end_angle=end,
            distance=0.0,
            text=text,
            dimstyle=STYLE,
            dxfattribs={"layer": "寸法"},
        ).render()

    def gravity_mark(self, center, radius):
        """重心の記号。4分割した円の、向かい合う2つを塗る。"""
        center = np.asarray(center, float)
        attributes = {"layer": "外形"}
        self.space.add_circle(tuple(center), radius, dxfattribs=attributes)
        for first in (0.0, 180.0):
            hatch = self.space.add_hatch(color=7, dxfattribs=attributes)
            turn = np.radians(np.linspace(first, first + 90.0, 13))
            arc = center + radius * np.column_stack([np.cos(turn), np.sin(turn)])
            hatch.paths.add_polyline_path([tuple(center), *map(tuple, arc)])


def text_width(value):
    """文字の高さを1としたときの、おおよその幅。全角は1.33、半角は0.67。"""
    return sum(0.67 if ord(c) < 0x100 else 1.33 for c in value)


def clip_right(points, limit):
    """x が limit を超える部分を切る。points は x が増える向きに並ぶ。"""
    points = np.asarray(points, float)
    if points[-1, 0] <= limit:
        return points
    keep = points[points[:, 0] < limit]
    y = np.interp(limit, points[:, 0], points[:, 1])
    return np.vstack([keep, [limit, y]])


# ---------------------------------------------------------------- 描く


class ThreeView:
    def __init__(self, aircraft, labels, scale):
        self.a = aircraft
        self.labels = labels
        self.sheet = Sheet(scale)
        self.s = scale
        self.cx = LEFT_TIP * scale + 1000.0 * aircraft.wing.y[-1]
        self.cut = CUT_X * scale
        if self.cx + 1000.0 * aircraft.wing.y[-1] <= self.cut:
            self.cut = math.inf
        self.numbers = {name: int(number) for number, name, _ in labels.parts}

    # 機体の座標 [m] → 図面 [mm]
    def plan(self, x, y):
        return np.stack(
            np.broadcast_arrays(
                self.cx + 1000.0 * np.asarray(y), PLAN_Y * self.s + 1000.0 * np.asarray(x)
            ),
            axis=-1,
        )

    def front(self, y, z):
        return np.stack(
            np.broadcast_arrays(
                self.cx + 1000.0 * np.asarray(y), FRONT_Y * self.s + 1000.0 * np.asarray(z)
            ),
            axis=-1,
        )

    def side(self, x, z):
        return np.stack(
            np.broadcast_arrays(
                SIDE_X * self.s - 1000.0 * np.asarray(z), PLAN_Y * self.s + 1000.0 * np.asarray(x)
            ),
            axis=-1,
        )

    def draw(self):
        self.draw_wing_plan()
        self.draw_wing_front()
        self.draw_wing_side()
        self.draw_body()
        self.draw_cowl()
        self.draw_tail()
        self.draw_fin()
        self.draw_pole()
        self.draw_legs()
        self.draw_center_lines()
        self.draw_plan_dimensions()
        self.draw_front_dimensions()
        self.draw_side_dimensions()
        self.draw_frame()
        self.draw_specs()
        self.draw_foils()
        self.draw_parts()
        return self.sheet.doc

    # ------------------------------------------------------------ 主翼

    @property
    def inner(self):
        """フィレットの外側の端 [m]"""
        return 0.5 * self.a.details.center_width

    def edge(self, values, y):
        return np.interp(y, self.a.wing.y, values)

    def wing_line(self, values, start=None):
        """翼幅方向の線の (y, 値)。start から翼端まで。"""
        w = self.a.wing
        start = self.inner if start is None else start
        outside = w.y > start
        return (
            np.append(start, w.y[outside]),
            np.append(np.interp(start, w.y, values), values[outside]),
        )

    def both_sides(self, points, layer, linetype="Continuous"):
        """右翼側の線を、左右両方に描く。右側は切る位置まで。"""
        left = points * [-1.0, 1.0] + [2.0 * self.cx, 0.0]
        self.sheet.line(left, layer, linetype)
        if points[0, 0] < self.cut:
            self.sheet.line(clip_right(points, self.cut), layer, linetype)

    def draw_wing_plan(self):
        w, sheet = self.a.wing, self.sheet
        chord = w.leading_edge - w.trailing_edge
        plank = w.leading_edge - w.plank * chord
        for values in (w.leading_edge, w.trailing_edge):
            y, line = self.wing_line(values)
            self.both_sides(self.plan(-line, y), "外形")
        # 後縁材（幅20 mm）と、右翼のプランクの後端
        inside = w.y <= w.ribs_end + 1e-9
        end = replace_wing(w, inside)
        y, line = self.wing_line_of(end, end.trailing_edge + 0.02)
        self.both_sides(self.plan(-line, y), "外形")
        y, line = self.wing_line_of(end, plank[inside])
        right = self.plan(-line, y)
        if right[0, 0] < self.cut:
            sheet.line(clip_right(right, self.cut), "外形")
        tip = -w.y[-1]
        sheet.line(self.plan(-np.array([w.leading_edge[-1], w.trailing_edge[-1]]), tip), "外形")
        if math.isinf(self.cut):
            sheet.line(
                self.plan(-np.array([w.leading_edge[-1], w.trailing_edge[-1]]), -tip), "外形"
            )
        # 左翼は骨組み、右翼はプランクを張った状態
        ribs = np.flatnonzero(inside & (w.y > self.inner))
        stations = [(w.y[i], w.half_rib[i]) for i in ribs] + [(self.inner, False)]
        for y, half in stations:
            front, back, middle = (
                self.edge(v, y) for v in (w.leading_edge, w.trailing_edge, plank)
            )
            last = middle if half else back
            sheet.line(self.plan([-front, -last], -y), "リブ")
            if not half and self.cx + 1000.0 * y < self.cut:
                sheet.line(self.plan([-middle, -back], y), "リブ")
        for tube in self.a.spars:
            y = np.array([tube.start, tube.end])
            radius = 0.0005 * np.array([tube.outer_start, tube.outer_end])
            y = self.along_to_y(y)
            outline = np.vstack(
                [self.plan(radius, -y), self.plan(-radius, -y)[::-1]]
            )
            sheet.line(outline, "桁", close=True)

    def wing_line_of(self, wing, values):
        start = self.inner
        outside = wing.y > start
        return (
            np.append(start, wing.y[outside]),
            np.append(np.interp(start, wing.y, values), values[outside]),
        )

    def along_to_y(self, position):
        """桁に沿った位置を、左右方向の位置にする。"""
        if self.a.wing.fold is None:
            return np.asarray(position, float)
        start, angle = self.a.wing.fold
        position = np.asarray(position, float)
        outer = np.maximum(position - start, 0.0) * math.cos(math.radians(angle))
        return np.minimum(position, start) + outer

    def draw_wing_front(self):
        w, sheet = self.a.wing, self.sheet
        half = 0.5 * w.thickness
        start = self.a.cowl.section[:, 0].max() if self.a.cowl else 0.0
        for sign in (1.0, -1.0):
            y, z = self.wing_line(w.z + sign * half, start)
            self.both_sides(self.front(y, z), "外形")
        for side in (-1.0, 1.0):
            if side < 0.0 or math.isinf(self.cut):
                z = w.z[-1] + half[-1] * np.array([1.0, -1.0])
                sheet.line(self.front(side * w.y[-1], z), "外形")
        for tube in self.a.spars:
            ends = np.array([tube.start, tube.end])
            along = ends
            if w.fold and ends[0] < w.fold[0] < ends[1]:
                along = np.array([ends[0], w.fold[0], ends[1]])
            y = self.along_to_y(along)
            z = np.interp(y, w.y, w.z)
            radius = 0.0005 * np.interp(along, ends, [tube.outer_start, tube.outer_end])
            for sign in (1.0, -1.0):
                self.both_sides(self.front(y, z + sign * radius), "桁", "DASHED")
            for i in (0, -1):
                points = self.front(np.full(2, y[i]), z[i] + radius[i] * np.array([1, -1]))
                self.both_sides(points, "桁", "DASHED")
        y, z = w.deflected.T
        self.both_sides(self.front(y, z), "外形")
        # 右翼を切ったところの折れ線
        if not math.isinf(self.cut):
            edge = (self.cut - self.cx) / 1000.0
            for middle, spread in (
                (self.plan(0.0, edge), 1000.0 * max(self.edge(w.leading_edge, edge), 0.2)),
                (self.front(edge, np.interp(edge, w.y, w.z)), 250.0),
            ):
                shape = np.array(
                    [[0, -2.0], [0, -0.6], [0.6, -0.4], [-0.6, 0.0], [0.6, 0.4], [0, 0.6], [0, 2.0]]
                )
                sheet.line(middle + shape * [200.0, spread], "外形")

    def draw_wing_side(self):
        """翼根・翼端材の付け根・翼端の断面と、それを結ぶ前縁と後縁。"""
        sections = (self.a.root_section, self.a.end_section, self.a.tip_section)
        for points in sections:
            self.sheet.line(self.side(points[:, 0], points[:, 1]), "外形", close=True)
        for pick in (np.argmin, np.argmax):
            edge = np.array([p[pick(p[:, 0])] for p in sections])
            self.sheet.line(self.side(edge[:, 0], edge[:, 1]), "外形")

    # ------------------------------------------------------------ 胴体・カウル

    def draw_body(self):
        body = self.a.body
        if body is None:
            return
        # カウルの中は破線にする
        inside = self.a.cowl.x.max() if self.a.cowl else -math.inf
        for sign in (1.0, -1.0):
            top = self.side(body.x, body.z + sign * body.radius_z)
            self.split_line(top, body.x, inside)
        for side in (1.0, -1.0):
            for sign in (1.0, -1.0):
                y = side * body.half_width + sign * body.radius_y
                self.split_line(self.plan(body.x, y), body.x, inside)
        for view, center, radius in (
            (self.side, body.z, body.radius_z),
            (self.plan, body.half_width, body.radius_y),
        ):
            ends = center[-1] + radius[-1] * np.array([1.0, -1.0])
            self.sheet.line(view(body.x[-1], ends), "外形")

    def split_line(self, points, x, limit):
        hidden = x <= limit
        if hidden.sum() > 1:
            self.sheet.line(points[hidden], "桁", "DASHED")
        if not hidden.all():
            first = max(int(np.argmin(hidden)) - 1, 0)
            self.sheet.line(points[first:], "外形")

    def draw_cowl(self):
        cowl, w = self.a.cowl, self.a.wing
        if cowl is None:
            return
        sheet = self.sheet
        for side in (1.0, -1.0):
            sheet.line(self.plan(cowl.x, side * cowl.half_width), "カウル")
            sheet.line(self.front(side * cowl.section[:, 0], cowl.section[:, 1]), "カウル")
        outline = np.vstack(
            [self.side(cowl.x, cowl.upper), self.side(cowl.x, cowl.lower)[::-1]]
        )
        sheet.line(outline, "カウル", close=True)
        # 主翼とカウルをつなぐフィレット。主翼の端では翼幅方向、カウルでは輪郭に沿わせる
        for edge, reach in ((w.leading_edge, -0.05), (w.trailing_edge, 0.4)):
            start = np.array([-self.edge(edge, self.inner), self.inner])
            x = min(start[0] + reach, cowl.x.max())
            y = np.interp(x, cowl.x, cowl.half_width)
            if y >= self.inner:
                continue
            slope = np.interp(x + 0.01, cowl.x, cowl.half_width) - y
            tangent = np.array([0.01, slope]) / math.hypot(0.01, slope) * abs(reach)
            curve = _hermite(start, np.array([x, y]), np.array([0.0, y - self.inner]), tangent * np.sign(reach))
            for side in (1.0, -1.0):
                sheet.line(self.plan(curve[:, 0], side * curve[:, 1]), "カウル")

    # ------------------------------------------------------------ 尾翼

    def draw_tail(self):
        t, sheet, d = self.a.tail, self.sheet, self.a.details
        lead, trail = t.arm - t.leading_edge, t.arm - t.trailing_edge
        plank = lead + 0.4 * (trail - lead)  # プランクは前縁から40%まで
        for side in (-1.0, 1.0):
            y = side * t.position
            for x in (lead, trail, trail - 0.02):
                sheet.line(self.plan(x, y), "外形")
            for i, position in enumerate(y):
                first = lead[i] if side < 0.0 else plank[i]
                sheet.line(self.plan([first, trail[i]], position), "リブ")
            sheet.line(self.plan([lead[-1], trail[-1]], y[-1]), "リブ")
            # 翼端材。前縁側の角を丸める
            outer, r = y[-1] + side * d.tail_tip_width, 0.5 * d.tail_tip_width
            tip = [(lead[-1], y[-1]), (lead[-1] + 0.3 * r, y[-1] + side * r)]
            tip += [(lead[-1] + 2.0 * r, outer), (trail[-1], outer), (trail[-1], y[-1])]
            x, y_tip = np.array(tip).T
            sheet.line(self.plan(x, y_tip), "外形")
        sheet.line(self.plan(plank, t.position), "外形")
        radius = 0.0005 * d.tail_spar_diameter
        for sign in (1.0, -1.0):
            sheet.line(self.plan([t.arm + sign * radius] * 2, [-t.position[-1], 0.0]), "桁")
        thickness = float(np.ptp(t.foil[:, 1]))
        half = 0.5 * thickness * (trail - lead)
        y = np.concatenate([-t.position[::-1], t.position])
        z = np.concatenate([half[::-1], half])
        outline = np.vstack([self.front(y, t.height + z), self.front(y, t.height - z)[::-1]])
        sheet.line(outline, "外形", close=True)
        for side in (-1.0, 1.0):
            outer = side * (t.position[-1] + d.tail_tip_width)
            tip = self.front(
                [side * t.position[-1], outer, outer, side * t.position[-1]],
                t.height + half[-1] * np.array([1.0, 0.5, -0.5, -1.0]),
            )
            sheet.line(tip, "外形")
        points = _place_foil(t.foil, lead[0], trail[0])
        sheet.line(self.side(points[:, 0], t.height + points[:, 1]), "外形", close=True)
        center = self.side(t.arm, t.height)
        sheet.space.add_circle(tuple(center), 1000.0 * radius, dxfattribs={"layer": "桁"})

    def draw_fin(self):
        f, sheet = self.a.fin, self.sheet
        z = f.height + f.position
        lead, trail = f.arm - f.leading_edge, f.arm - f.trailing_edge
        sheet.line(self.side(lead, z), "外形")
        sheet.line(self.side(trail, z), "外形")
        for i in (0, -1):
            sheet.line(self.side([lead[i], trail[i]], z[i]), "外形")
        hinge = trail - np.linspace(*f.control, len(z)) * (trail - lead)
        for gap in (0.0, 0.015):  # 安定板と舵面のすき間 15 mm
            sheet.line(self.side(hinge - gap, z), "外形")
        points = _place_foil(f.foil, lead[0], trail[0])
        sheet.line(self.plan(points[:, 0], points[:, 1]), "外形", close=True)
        half = 0.5 * float(np.ptp(f.foil[:, 1])) * (trail - lead)
        outline = np.vstack([self.front(half, z), self.front(-half, z)[::-1]])
        sheet.line(outline, "外形", close=True)

    def draw_pole(self):
        """尾翼より後ろに伸びるパイプ。胴体の後端から引く。"""
        d, body = self.a.details, self.a.body
        if d.pole_end is None or body is None or d.pole_end <= body.x[-1]:
            return
        x, r = np.array([body.x[-1], d.pole_end]), 0.0005 * d.pole_diameter
        for view, center in ((self.side, body.z[-1]), (self.plan, 0.0)):
            outline = np.vstack([view(x, center + r), view(x, center - r)[::-1]])
            self.sheet.line(outline, "外形", close=True)

    # ------------------------------------------------------------ 補助脚・中心線

    def draw_legs(self):
        d, sheet = self.a.details, self.sheet
        r = 0.0005 * d.leg_diameter
        top = -0.5 * float(np.interp(d.leg_y, self.a.wing.y, self.a.wing.thickness))
        foot = 0.08  # 先端の細い部分の長さ [m]
        for side in (-1.0, 1.0):
            for radius, z in (
                (r, (top, -d.leg_length + foot)),
                (0.6 * r, (-d.leg_length + foot, -d.leg_length)),
            ):
                y = side * d.leg_y + radius * np.array([1.0, 1.0, -1.0, -1.0])
                sheet.line(self.front(y, [z[0], z[1], z[1], z[0]]), "外形", close=True)
        angle = math.radians(d.leg_angle)
        along = np.array([math.cos(angle), -math.sin(angle)])  # (x, z)
        across = np.array([-along[1], along[0]])
        ends = np.array([0.06, d.leg_length])
        for sign in (1.0, -1.0):
            x, z = (ends[:, None] * along + sign * r * across).T
            sheet.line(self.side(x, z), "外形")
        center = self.side(*(d.leg_length * along))
        sheet.space.add_circle(tuple(center), 37.0, dxfattribs={"layer": "外形"})

    def draw_center_lines(self):
        w, sheet = self.a.wing, self.sheet
        margin = 1.0
        nose, end = overall_length(self.a)
        right = min(self.cx + 1000.0 * (w.y[-1] + margin), self.cut)
        for y in (PLAN_Y * self.s, FRONT_Y * self.s):
            sheet.line([(self.cx - 1000.0 * (w.y[-1] + margin), y), (right, y)], "中心線", "CENTER")
        sheet.line(self.plan([nose - 0.6, end + 0.4], 0.0), "中心線", "CENTER")
        sheet.line(self.front(0.0, [-0.5, self.a.tail.height + 0.4]), "中心線", "CENTER")
        t = self.a.tail
        half = t.position[-1]
        sheet.line(self.plan(t.arm, [-half, half]), "中心線", "CENTER")
        sheet.line(self.side(0.0, [1.3, -0.9]), "中心線", "CENTER")
        for center in (self.plan(0.0, 0.0), self.side(0.0, 0.0)):
            sheet.gravity_mark(center, 100.0)

    # ------------------------------------------------------------ 寸法

    def draw_plan_dimensions(self):
        w, sheet, t, d = self.a.wing, self.sheet, self.a.tail, self.a.details
        base = PLAN_Y * self.s - 1000.0 * max(self.nose_length(), 1.7) - 14.0 * self.s
        stations = [self.inner, *(y for y in w.stations if y > self.inner + 0.2)]
        for start, end in zip(stations[1:], stations[:-1]):
            sheet.dimension(
                self.plan(0.0, -start), self.plan(0.0, -end), (self.cx, base)
            )
        sheet.dimension(
            self.plan(0.0, -self.inner), self.plan(0.0, self.inner), (self.cx, base)
        )
        for y in stations[1:]:
            front, back = (self.edge(v, y) for v in (w.leading_edge, w.trailing_edge))
            start, end = self.plan(-front, -y), self.plan(-back, -y)
            gap = (0.5 * text_width("0000") * DIM_TEXT + 9.0) * self.s
            sheet.dimension(
                start,
                end,
                start,
                angle=90.0,
                location=(start[0] - 5.0 * self.s, start[1] - gap),
                override={"dimtmove": 2, "dimse1": 1, "dimse2": 1, "dimtofl": 1},
                text_rotation=90.0,
            )
        # 全幅。右翼を切ったときは、切ったところまで寸法線を引く
        span = 2000.0 * w.y[-1]
        low = base - 28.0 * self.s
        if math.isinf(self.cut):
            sheet.dimension(self.plan(0.0, -w.y[-1]), self.plan(0.0, w.y[-1]), (self.cx, low))
        else:
            left = self.cx - 0.5 * span
            attributes = {"layer": "寸法"}
            sheet.line([(left, low), (self.cut, low)], "寸法")
            sheet.line([(left, PLAN_Y * self.s), (left, low - 1.25 * self.s)], "寸法")
            size = 5.0 * self.s
            sheet.space.add_solid(
                [(left, low), (left + size, low + size / 6), (left + size, low - size / 6)],
                dxfattribs=attributes,
            )
            sheet.text(
                f"{span:.0f}", (self.cx - 20.0 * self.s, low + self.s), DIM_TEXT, "寸法", Align.BOTTOM_CENTER
            )
        # リブの間隔。内側と、短いリブが混じる外側の1か所ずつ
        self.draw_rib_spacing()
        # 水平尾翼
        half = t.position[-1]
        lead, trail = t.arm - t.leading_edge, t.arm - t.trailing_edge
        top = self.plan(trail.max(), 0.0)[1]
        if len(t.position) > 1:
            a, b = (self.plan(trail[-1], -y) for y in t.position[[-1, -2]])
            sheet.dimension(a, b, (0.0, top + 6.0 * self.s))
        sheet.dimension(
            self.plan(trail[-1], -half), self.plan(trail[-1], half), (0.0, top + 15.0 * self.s)
        )
        a, b = self.plan(lead[-1], half), self.plan(trail[-1], half)
        sheet.dimension(a, b, (a[0] + 1000.0 * d.tail_tip_width + 14.0 * self.s, 0.0), angle=90.0)
        # ラダーの舵角
        hinge = self.plan(self.fin_hinge(), 0.0)
        reach = top - hinge[1] + 32.0 * self.s
        for sign in (1.0, -1.0):
            turn = math.radians(90.0 + sign * d.rudder_range)
            end = hinge + reach * np.array([math.cos(turn), math.sin(turn)])
            sheet.line([hinge, end], "中心線", "DASHED")
        sheet.angle(
            hinge, reach, 90.0 - d.rudder_range, 90.0 + d.rudder_range, f"±{d.rudder_range:g}°"
        )
        self.draw_plan_notes()

    def nose_length(self):
        return -overall_length(self.a)[0]

    def fin_hinge(self):
        """下端での、ラダーの回転中心の位置 [m]"""
        f = self.a.fin
        chord = f.leading_edge[0] - f.trailing_edge[0]
        return f.arm - f.trailing_edge[0] - f.control[0] * chord

    def draw_rib_spacing(self):
        w = self.a.wing
        full = np.flatnonzero(~w.half_rib & (w.y > self.inner) & (w.y <= w.ribs_end + 1e-9))
        shown = [i for i in full if self.cx + 1000.0 * w.y[i] < self.cut - 1000.0]
        gaps = {}
        for a, b in zip(shown, shown[1:]):
            gaps.setdefault(round(1000.0 * (w.y[b] - w.y[a]) / 5.0), []).append((a, b))
        for pairs in sorted(gaps.values(), key=len, reverse=True)[:2]:
            a, b = pairs[len(pairs) // 2]
            start, end = (self.plan(-w.trailing_edge[i], w.y[i]) for i in (a, b))
            self.sheet.dimension(start, end, (0.0, start[1] + 13.0 * self.s))

    def draw_plan_notes(self):
        sheet, w, t = self.sheet, self.a.wing, self.a.tail
        mm = self.s
        for i, tube in enumerate(self.a.spars):
            y = self.along_to_y(0.5 * (tube.start + tube.end))
            if tube.start <= 0.0:
                y = 0.5 * (self.inner + tube.end)
            tip = self.plan(0.0, -y)
            top = self.plan(self.edge(-w.trailing_edge, y), -y)[1]
            sizes = sorted((tube.outer_start, tube.outer_end))
            label = diameter_label(*sizes)
            x = tip[0] - (text_width(label) * NOTE_TEXT + 8.0) * mm
            if i == 0:
                x = tip[0] - 14.0 * mm
            position = (x, top + (16.0 if i else 30.0) * mm)
            sheet.note(label, tip, position)
            if sizes[1] > sizes[0]:
                ratio = 1000.0 * (tube.end - tube.start) / (sizes[1] - sizes[0])
                self.taper_note(ratio, (tip[0] + 2.0 * mm, top + 8.0 * mm))
        label = f"CFRP φ{self.a.details.tail_spar_diameter:.0f}"
        y = -0.7 * t.position[-1]
        low = self.plan(t.arm - t.leading_edge.max(), y)
        sheet.note(label, self.plan(t.arm, y), low + [-22.0 * mm, -30.0 * mm])
        body = self.a.body
        if body is not None:
            main = body.x >= body.main_start - 1e-9
            sizes = 2000.0 * body.radius_z[main]
            tip = self.plan(0.75 * body.x[-1], body.radius_y[-1])
            sheet.note(
                diameter_label(sizes.min(), sizes.max()), tip, tip + [18.0 * mm, -32.0 * mm]
            )
            length = 1000.0 * float(np.ptp(body.x[main]))
            if np.ptp(sizes) > 0.0:
                self.taper_note(length / float(np.ptp(sizes)), tip + [16.0 * mm, -8.0 * mm])
        # 部品番号
        tail_y = t.position[-1] + 0.5 * self.a.details.tail_tip_width
        self.number("主翼ウィングレット", self.plan(0.0, -0.5 * (w.ribs_end + w.y[-1])), (-14, 40))
        self.number("尾翼ウィングレット", self.plan(t.arm + 0.2, tail_y), (10, -36))
        self.number("補助脚", self.plan(0.0, self.a.details.leg_y), (4, 48))
        cowl = self.a.cowl
        if cowl is not None:
            self.number("カウル外皮", self.plan(0.5 * cowl.x.max(), -0.15), (-14, 40))
            self.number("キャノピ", self.plan(0.7 * cowl.x.min(), 0.12), (26, -8))

    def number(self, name, tip, offset):
        """部品表の番号。表にない部品は書かない。"""
        if name in self.numbers:
            mark = circled(self.numbers[name])
            self.sheet.note(mark, tip, np.asarray(tip) + np.array(offset) * self.s)

    def taper_note(self, ratio, position):
        """テーパーの記号と 1:n。position は記号の左端。"""
        x, y = position
        mm = self.s
        self.sheet.line([(x, y), (x + 32.0 * mm, y)], "注記")
        wedge = [(x + 2.0 * mm, y), (x + 10.0 * mm, y + mm), (x + 10.0 * mm, y - mm)]
        self.sheet.line(wedge, "注記", close=True)
        self.sheet.text(f"1:{ratio:.0f}", (x + 12.0 * mm, y + mm), 6.0)

    def draw_front_dimensions(self):
        w, sheet, d = self.a.wing, self.sheet, self.a.details
        mm = self.s
        base = FRONT_Y * mm - 1000.0 * d.leg_length - 12.0 * mm
        base = max(base, (FIXED_BOXES_TOP + 14.0) * mm)
        # 桁の継ぎ目（外側の桁が始まる位置）と、上反角が付く位置
        joints = [tube.start for tube in self.a.spars[1:]]
        fold = w.fold[0] if w.fold else math.inf
        flat = sorted({0.0, *(j for j in joints if j < fold), *([fold] if w.fold else [])})
        for start, end in zip(flat[1:], flat[:-1]):
            sheet.dimension(
                self.front(-start, 0.0), self.front(-end, 0.0), (0.0, base)
            )
        sheet.dimension(self.front(0.0, 0.0), self.front(d.leg_y, -d.leg_length), (0.0, base))
        names = [(j, "接合部") for j in joints] + ([(fold, "上反部")] if w.fold else [])
        for position, name in names:
            y = self.along_to_y(position)
            place = self.front(-y, 0.0)
            low = base - 11.0 * mm
            if position > fold:  # 斜めの寸法線の下に置く
                low += 1000.0 * float(np.interp(y, w.y, w.z)) - 6.0 * mm
            sheet.text(name, (place[0], low), 8.0, align=Align.LEFT)
        if w.fold:
            outer = [fold, *(j for j in joints if j > fold)]
            outer.append(max(self.a.spars[-1].end, outer[-1]))
            angle = math.radians(w.fold[1])
            shift = np.array([-math.sin(angle), -math.cos(angle)]) * (FRONT_Y * mm - base)
            for start, end in zip(outer[1:], outer[:-1]):
                a, b = (
                    self.front(-self.along_to_y(v), np.interp(self.along_to_y(v), w.y, w.z))
                    for v in (start, end)
                )
                sheet.dimension(a, b, a + shift, angle=-w.fold[1])
            if not math.isinf(self.cut):
                corner = self.front(fold, 0.0)
                radius = self.cut - corner[0] - 30.0 * mm
                if radius > 20.0 * mm:
                    end = corner + np.array([radius + 20.0 * mm, 0.0])
                    sheet.line([corner, end], "中心線", "DASHED")
                    sheet.angle(corner, radius, 0.0, w.fold[1])
        # たわみ
        tip = w.deflected[-1]
        flat_tip, bent = self.front(-w.y[-1], w.z[-1]), self.front(-tip[0], tip[1])
        sheet.dimension(flat_tip, bent, (flat_tip[0] - 18.0 * mm, 0.0), angle=90.0)
        i = int(0.65 * len(w.y))
        point = self.front(-w.deflected[i, 0], w.deflected[i, 1])
        sheet.note("定常飛行時のたわみ", point, point + [2.0 * mm, 26.0 * mm])
        a, b = self.front(d.leg_y, -d.leg_length), self.front(d.leg_y, 0.0)
        sheet.dimension(a, b, (a[0] + 16.0 * mm, 0.0), angle=90.0)

    def draw_side_dimensions(self):
        sheet, t, f, d = self.sheet, self.a.tail, self.a.fin, self.a.details
        mm = self.s
        nose, end = overall_length(self.a)
        left = self.side(0.0, t.height)[0]
        x = left - 6.0 * mm
        # 前後方向
        cowl, body = self.a.cowl, self.a.body
        z_nose = 0.0
        if cowl is not None:
            z_nose = 0.5 * (cowl.upper[0] + cowl.lower[0])
        z_end = body.z[-1] if body is not None else t.height
        front, origin, rear = self.side(nose, z_nose), self.side(0.0, 0.0), self.side(end, z_end)
        middle = left + 18.0 * mm
        sheet.dimension(front, origin, (middle, 0.0), angle=90.0)
        sheet.dimension(origin, self.side(t.arm, t.height), (middle, 0.0), angle=90.0)
        sheet.dimension(front, rear, (SIDE_X * mm + 56.0 * mm, 0.0), angle=90.0)
        lead, trail = t.arm - t.leading_edge[0], t.arm - t.trailing_edge[0]
        sheet.dimension(
            self.side(lead, t.height), self.side(trail, t.height), (x - 16.0 * mm, 0.0), angle=90.0
        )
        bottom = f.arm - f.leading_edge[0], f.arm - f.trailing_edge[0]
        sheet.dimension(
            self.side(bottom[0], f.height),
            self.side(bottom[1], f.height),
            (x - 44.0 * mm, 0.0),
            angle=90.0,
        )
        # 高さ方向
        z = f.height + f.position
        top = self.side(max(end, bottom[1]), 0.0)[1] + 8.0 * mm
        sheet.dimension(self.side(bottom[1], z[-1]), self.side(bottom[1], z[0]), (0.0, top))
        if body is not None:
            sheet.dimension(
                self.side(body.x[-1], body.z[-1]), self.side(0.0, 0.0), (0.0, top + 14.0 * mm)
            )
        if cowl is not None:
            low = front[1] - 14.0 * mm
            i, j = int(np.argmax(cowl.upper)), int(np.argmin(cowl.lower))
            sheet.dimension(
                self.side(cowl.x[i], cowl.upper[i]),
                self.side(cowl.x[j], cowl.lower[j]),
                (0.0, low),
            )
        # 水平尾翼と補助脚の角度
        center = self.side(t.arm, t.height)
        reach = 1000.0 * (t.arm - lead) + 34.0 * mm
        for sign in (1.0, -1.0):
            turn = math.radians(270.0 + sign * d.elevator_range)
            direction = np.array([math.cos(turn), math.sin(turn)])
            sheet.line([center - 0.6 * reach * direction, center + reach * direction], "中心線", "DASHED")
        sheet.angle(
            center,
            reach - 6.0 * mm,
            270.0 - d.elevator_range,
            270.0 + d.elevator_range,
            f"±{d.elevator_range:g}°",
        )
        sheet.angle(origin, 800.0, 90.0 - d.leg_angle, 90.0)
        control = f.control[0] * (bottom[1] - bottom[0])
        self.number("ラダー舵面", self.side(bottom[1] - 0.6 * control, f.height + 0.3), (26, 14))
        self.number("垂直安定板", self.side(bottom[0] + 0.1, f.height + 0.15), (20, -6))

    # ------------------------------------------------------------ 表と文字

    def draw_frame(self):
        left, low, right, top = FRAME
        sheet, mm = self.sheet, self.s
        corners = [(left, low), (right, low), (right, top), (left, top)]
        sheet.line([sheet.at(*c) for c in corners], "図枠", close=True)
        sheet.text(self.labels.name, sheet.at(100.0, 745.0), 52.0, "図枠")
        end = 100.0 + 52.0 * text_width(self.labels.name) + 14.0
        sheet.text(f"1/{mm:g}", sheet.at(end, 745.0), 10.0, "図枠")
        sheet.text(self.labels.team, sheet.at(end + 38.0, 750.0), 40.0, "図枠")
        width = max((text_width(role) for role, _ in self.labels.people), default=0.0)
        for i, (role, name) in enumerate(self.labels.people):
            y = 690.0 - 24.0 * i
            sheet.text(role, sheet.at(698.0, y), 15.0, "図枠")
            sheet.text(f"：{name}", sheet.at(698.0 + 15.0 * width, y), 15.0, "図枠")

    def draw_specs(self):
        sheet, (left, low) = self.sheet, SPEC_TABLE
        height, count = 20.0, max(map(len, self.labels.specs)) + 1
        columns, widths = (left + 5.0, left + 270.0), (135.0, 130.0)
        top = low + height * count + 1.0
        right = left + 510.0
        box = [(left, low), (right, low), (right, top + 32.0), (left, top + 32.0)]
        sheet.line([sheet.at(*c) for c in box], "諸元", close=True)
        sheet.text("主要諸元", sheet.at(left + 5.0, top + 9.0), 16.0, "諸元")
        for rows, x, width in zip(self.labels.specs, columns, widths):
            for i, (name, value) in enumerate(rows):
                y = top - height * (i + 1) + 5.0  # 罫線の5 mm上
                sheet.text(name, sheet.at(x, y), 12.0, "諸元")
                sheet.text(value, sheet.at(x + width, y), 12.0, "諸元")
        for i in range(count + 1):
            y = low + 1.0 + height * i
            sheet.line([sheet.at(left + 2.0, y), sheet.at(right - 2.0, y)], "諸元")
        y = low + 5.0
        sheet.text("操縦方法", sheet.at(columns[0], y), 12.0, "諸元")
        sheet.text(self.labels.control, sheet.at(columns[0] + widths[0], y), 12.0, "諸元")

    def draw_foils(self):
        left, low, right, top = FOIL_BOX
        sheet = self.sheet
        box = [(left, low), (right, low), (right, top), (left, top)]
        sheet.line([sheet.at(*c) for c in box], "諸元", close=True)
        sheet.text("使用翼型", sheet.at(left + 5.0, top - 13.0), 8.0, "諸元")
        width = (right - left) / max(len(self.labels.foils), 1)
        size = 0.6 * width
        for i, (title, name, points) in enumerate(self.labels.foils):
            x = left + width * i
            sheet.text(f"{title}  {name}", sheet.at(x + 9.0, top - 24.0), 5.6, "諸元")
            foil = sheet.at(x + 0.2 * width, low + 10.0) + points * size * self.s
            sheet.line(foil, "諸元", close=True)

    def draw_parts(self):
        if not self.labels.parts:
            return
        sheet, (left, low) = self.sheet, PARTS_TABLE
        height, right = 10.0, FRAME[2]
        for i, (number, name, material) in enumerate(self.labels.parts):
            y = low + height * i
            row = sheet.at(0.0, y + 2.0)[1]
            sheet.text(
                f"{number:.0f}", (sheet.at(left + 9.0, 0.0)[0], row), 6.0, "部品表", Align.RIGHT
            )
            sheet.text(name, (sheet.at(left + 13.0, 0.0)[0], row), 6.0, "部品表")
            sheet.text(material, (sheet.at(left + 99.0, 0.0)[0], row), 6.0, "部品表")
            sheet.line([sheet.at(left, y + height), sheet.at(right, y + height)], "部品表")
        top = low + height * len(self.labels.parts)
        for x in (left, left + 11.0, left + 96.0):
            sheet.line([sheet.at(x, low), sheet.at(x, top)], "部品表")


def replace_wing(wing, keep):
    """リブの範囲だけを取り出した主翼。"""
    names = ("y", "z", "leading_edge", "trailing_edge", "thickness", "half_rib")
    return replace(wing, **{n: getattr(wing, n)[keep] for n in names})


def diameter_label(small, large):
    small, large = round(small), round(large)
    return f"CFRP φ{large}" if small == large else f"CFRP {small}≦φ≦{large}"


def circled(number):
    return CIRCLED[number - 1] if 1 <= number <= len(CIRCLED) else f"({number})"


def _hermite(start, end, start_slope, end_slope, count=25):
    t = np.linspace(0.0, 1.0, count)[:, None]
    return (
        (2 * t**3 - 3 * t**2 + 1) * start
        + (t**3 - 2 * t**2 + t) * start_slope
        + (3 * t**2 - 2 * t**3) * end
        + (t**3 - t**2) * end_slope
    )


def _place_foil(points, lead, trail):
    """コード長1の翼型を、前縁 lead から後縁 trail までに置く。"""
    points = np.asarray(points, float)
    return points * (trail - lead) + [lead, 0.0]


def add_fixed_figures(doc, path, scale):
    """機体の形によらない図（パイロット姿勢など）を、1/25 で描いた DXF から重ねる。"""
    source = ezdxf.readfile(path)
    block = doc.blocks.new("固定図")
    importer = Importer(source, doc)
    importer.import_entities(source.modelspace(), block)
    importer.finalize()
    size = scale / 25.0
    doc.modelspace().add_blockref(
        "固定図", (0.0, 0.0), dxfattribs={"xscale": size, "yscale": size, "zscale": size}
    )


def draw_three_view(aircraft, labels, scale=25.0, fixed_figures=None):
    """三面図の ezdxf の図面を作る。fixed_figures は重ねる DXF のパス。"""
    doc = ThreeView(aircraft, labels, scale).draw()
    if fixed_figures is not None:
        add_fixed_figures(doc, fixed_figures, scale)
    width, height = (scale * v for v in PAPER)
    doc.set_modelspace_vport(height=height, center=(0.5 * width, 0.5 * height))
    return doc


def save_pdf(doc, path, scale):
    """A0横のPDFに、尺度どおりの大きさで保存する。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from ezdxf.addons.drawing import Frontend, RenderContext
    from ezdxf.addons.drawing.config import (
        BackgroundPolicy,
        ColorPolicy,
        Configuration,
    )
    from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
    from ezdxf.fonts import fonts
    from ezdxf.npshapes import to_matplotlib_path
    from matplotlib.patches import PathPatch

    class Backend(MatplotlibBackend):
        """文字の輪郭を、フォントが決めた向きのまま塗る。

        元の処理は外接四角形で穴を判定するので、「0」や「直」の中が塗りつぶされる。
        """

        def draw_filled_paths(self, paths, properties):
            paths = list(paths)
            if paths:
                patch = PathPatch(
                    to_matplotlib_path(paths),
                    color=properties.color,
                    linewidth=0,
                    zorder=self._get_z(),
                )
                self.ax.add_patch(patch)

    font = next((f for f in PDF_FONTS if fonts.font_manager.has_font(f)), None)
    original = {style: style.dxf.font for style in doc.styles}
    figure = plt.figure(figsize=[v / 25.4 for v in PAPER])
    try:
        if font:
            for style in original:
                style.dxf.font = font
        axes = figure.add_axes([0, 0, 1, 1])
        config = Configuration(
            background_policy=BackgroundPolicy.WHITE, color_policy=ColorPolicy.BLACK
        )
        Frontend(RenderContext(doc), Backend(axes), config=config).draw_layout(
            doc.modelspace(), finalize=False
        )
        axes.set_xlim(0.0, PAPER[0] * scale)
        axes.set_ylim(0.0, PAPER[1] * scale)
        axes.set_axis_off()
        figure.savefig(Path(path))
    finally:
        for style, name in original.items():
            style.dxf.font = name
        plt.close(figure)
