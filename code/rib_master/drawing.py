"""リブ型紙に描く輪郭補助線・穴・番号の共通作図関数をまとめる。"""

import numpy as np
import ezdxf
from ezdxf.math import offset_vertices_2d

from .presets import RibGeneratorConfig

mode = "lasercut"
peephole_length = 10
protrude_length = 1


def configure(config: RibGeneratorConfig) -> None:
    """生成設定のうち作図関数が参照する値を反映する。"""
    global mode, peephole_length, protrude_length
    mode = config.mode
    peephole_length = config.peephole_length
    protrude_length = config.protrude_length


def offset_closed_outline_outward(points: np.ndarray, distance: float) -> np.ndarray:
    """閉じた輪郭を外側へ ``distance`` [mm] オフセットする。"""
    outline = np.asarray(points, dtype=float)
    if distance <= 0 or len(outline) < 3:
        return outline

    # 連続した重複点はゼロ長線分となり、offset_vertices_2d が
    # ZeroDivisionError を起こすため、オフセット前に除去する。
    if len(outline) >= 2:
        different_from_previous = np.any(
            ~np.isclose(outline[1:], outline[:-1], atol=1e-9), axis=1
        )
        outline = outline[np.r_[True, different_from_previous]]

    # 重複した終点は offset_vertices_2d には渡さない。
    if np.allclose(outline[0], outline[-1]):
        outline = outline[:-1]
    if len(outline) < 3:
        return outline

    # 反時計回りでは左側が内側、時計回りでは右側が内側となる。
    signed_area = 0.5 * np.sum(
        outline[:, 0] * np.roll(outline[:, 1], -1)
        - np.roll(outline[:, 0], -1) * outline[:, 1]
    )
    if np.isclose(signed_area, 0.0):
        return outline
    offset = -distance if signed_area > 0 else distance
    try:
        return np.asarray(list(offset_vertices_2d(outline, offset, closed=True)))
    except ZeroDivisionError:
        # 不正な輪郭が混ざっていても型紙生成を停止させず、補正前輪郭を使う。
        return outline


def create_doc(layer_color: int = 1, lineweight: int = 50):
    """DXFドキュメントを作成し、作図用レイヤとモデル空間を返す。"""
    # レーザー加工ソフトとの互換性を優先し、AutoCAD 2000 DXFで出力する。
    doc = ezdxf.new("R2000", setup=True)
    msp = doc.modelspace()
    try:
        doc.layers.new(
            name="Layer",
            dxfattribs={"color": layer_color, "lineweight": lineweight},
        )
    except ezdxf.DXFError:
        pass
    try:
        doc.layers.new(name="NumLabel", dxfattribs={"color": 1, "lineweight": 15})
    except ezdxf.DXFError:
        pass
    return doc, msp


def nearest_next_index(dat, x):
    index = next((i for i, point in enumerate(dat) if point[0] > x), None)
    return index


def rotate_points(points, center, angle_degrees):
    angle_radians = np.radians(angle_degrees)
    rotation_matrix = np.array(
        [
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)],
        ]
    )
    translated_points = points - center
    rotated_points = np.dot(translated_points, rotation_matrix)
    rotated_points += center
    return rotated_points


def find_line_intersection(curve, point, alpha):
    intersections = []

    # alpha==0 は垂直線
    if alpha == 0:
        x_vertical = point[0]
        for i in range(len(curve) - 1):
            x1, y1 = curve[i]
            x2, y2 = curve[i + 1]
            if (x1 <= x_vertical <= x2) or (x2 <= x_vertical <= x1):
                # 線形補間
                if x2 != x1:
                    y_intersection = y1 + (y2 - y1) * (x_vertical - x1) / (x2 - x1)
                else:
                    y_intersection = y1
                intersections.append((x_vertical, y_intersection))
    else:
        a = np.tan(np.radians(90 + alpha))
        b = point[1] - a * point[0]
        for i in range(len(curve) - 1):
            x1, y1 = curve[i]
            x2, y2 = curve[i + 1]
            denom = a * (x2 - x1) - (y2 - y1)
            if abs(denom) < 1e-12:
                continue
            x_intersection = (x2 * (y1 - b) - x1 * (y2 - b)) / denom
            y_intersection = a * x_intersection + b
            # 区間内判定
            if (
                min(x1, x2) - 1e-9 <= x_intersection <= max(x1, x2) + 1e-9
                and min(y1, y2) - 1e-9 <= y_intersection <= max(y1, y2) + 1e-9
            ):
                intersections.append((x_intersection, y_intersection))

    return np.array(intersections)


def find_circle_intersection(curve, center, radius):
    intersections = []
    for i in range(len(curve) - 1):
        x1, y1 = curve[i]
        x2, y2 = curve[i + 1]
        d1 = np.hypot(x1 - center[0], y1 - center[1])
        d2 = np.hypot(x2 - center[0], y2 - center[1])
        if (d1 < radius and d2 > radius) or (d1 > radius and d2 < radius):
            t = (radius - d1) / (d2 - d1 + 1e-12)
            x_intersection = (1 - t) * x1 + t * x2
            y_intersection = (1 - t) * y1 + t * y2
            intersections.append((x_intersection, y_intersection))
    return np.array(intersections)


def divide_dat(dat, start, end):
    """翼型下部のあるx位置からあるx位置までを分割して返す。範囲外は最近傍に丸める"""
    dat_lower = dat[np.argmin(dat[:, 0]) :].copy()
    start_index = np.argmin(np.abs(dat_lower[:, 0] - start))
    if dat_lower[start_index][0] < start:
        start_index += 1
    end_index = np.argmin(np.abs(dat_lower[:, 0] - end))
    if dat_lower[end_index][0] > end:
        end_index -= 1
    return dat_lower[start_index : end_index + 1]


def add_line_inside_foil(
    msp,
    dat,
    point,
    alpha,
    point_ref,
    inward_length=1,
    outward_length=1,
    peephole=False,
    peephole_max=3,  # ← 追加：窓の最大個数（1,2,3を想定） 2.5は３個の時のみぎはしをけした。
):
    intersections = find_line_intersection(dat, point, alpha)
    if len(intersections) == 0:
        return

    idx = (
        np.argsort(intersections[:, 1])
        if alpha == 0
        else np.argsort(intersections[:, 0])
    )
    a_local = intersections[idx[0]]
    b_local = intersections[idx[-1]]

    seg = b_local - a_local
    seg_len = np.linalg.norm(seg)
    if seg_len < 1e-9:
        return
    vec = seg / seg_len
    ortho = np.array([-vec[1], vec[0]])

    line_attrs = (
        {"layer": "Layer", "color": 7} if mode != "stilo_lazer" else {"layer": "Layer"}
    )
    msp.add_line(a_local + point_ref, b_local + point_ref, dxfattribs=line_attrs)

    if not peephole or peephole_max <= 0:
        return

    # 端の余白（はみ出し防止）
    margin_abs = peephole_length / 2.0 + protrude_length + 0.5
    m = min(0.45, margin_abs / seg_len)  # 相対マージン
    usable = 1 - 2 * m

    # 目標個数に応じた基準配置（相対座標）
    if peephole_max >= 3:
        base = np.array([0.2, 0.5, 0.8])
    elif peephole_max == 2:
        base = np.array([0.35, 0.65])
    elif peephole_max == 2.5:
        base = np.array([0.2, 0.45])
    else:
        base = np.array([0.5])

    # 長さが短いときは自動で中央寄せ＆個数削減
    if usable <= 0.0:
        ts = np.array([0.5])
    else:
        ts = m + usable * base
        if usable < 0.35:
            ts = np.array([m + usable * 0.5])  # 1個に削減

    for t in ts:
        p = a_local + t * seg
        p0 = p - (peephole_length / 2.0 + protrude_length) * vec
        p1 = p + (peephole_length / 2.0 + protrude_length) * vec
        msp.add_line(p0 + point_ref, p1 + point_ref, dxfattribs=line_attrs)

        hh = peephole_length / 2.0
        hw = peephole_length / 2.0
        c = p + point_ref
        left_side = c + hw * ortho
        top_left = c + hh * vec
        right_side = c - hw * ortho
        bottom_side = c - hh * vec
        square = np.array([left_side, top_left, right_side, bottom_side, left_side])
        msp.add_lwpolyline(square, dxfattribs={"layer": "Layer"})


def add_square(msp, square_center, vec, height, width):
    """vecはheight方向の単位ベクトル"""
    half_height = height / 2
    half_width = width / 2
    ortho = np.array([-vec[1], vec[0]])
    top_right = square_center + half_height * vec + half_width * ortho
    top_left = square_center + half_height * vec - half_width * ortho
    bottom_right = square_center - half_height * vec + half_width * ortho
    bottom_left = square_center - half_height * vec - half_width * ortho
    points = np.array([top_right, top_left, bottom_left, bottom_right, top_right])
    msp.add_lwpolyline(points, dxfattribs={"layer": "Layer"})


def add_tangedsquare(msp, geo, point_ref, gap, x, width, depth, spar_center, alpha_rib):
    x = x * geo.chord_ref
    nvec = geo.nvec(x)
    square_center = rotate_points(
        np.array([abs(x), geo.y(x)]) + nvec * (gap + depth / 2) - spar_center,
        (0, 0),
        alpha_rib,
    )
    vec = rotate_points(nvec, (0, 0), alpha_rib)
    add_square(msp, square_center + point_ref, vec, depth, width)


def add_TEarc(msp, geo, point_ref, radius, spar_center, alpha_rib):
    TE_center = np.array([geo.chord_ref, 0])
    intersections = find_circle_intersection(geo.dat_out, TE_center, radius)
    rotated_TE_center = rotate_points(TE_center - spar_center, (0, 0), alpha_rib)
    rotated_intersections = rotate_points(
        intersections - spar_center, (0, 0), alpha_rib
    )
    start = rotated_intersections[0]
    start_angle = np.arctan2(
        start[1] - rotated_TE_center[1], start[0] - rotated_TE_center[0]
    )
    end = rotated_intersections[1]
    end_angle = np.arctan2(end[1] - rotated_TE_center[1], end[0] - rotated_TE_center[0])
    attrs = {"layer": "Layer", "color": 7}

    if mode == "print":
        msp.add_arc(
            center=rotated_TE_center + point_ref,
            radius=radius,
            start_angle=np.rad2deg(start_angle),
            end_angle=np.rad2deg(end_angle),
            dxfattribs=attrs,
        )
    elif mode in ("lasercut", "stilo_lazer"):
        start_end = start + protrude_length * np.array(
            [-np.sin(start_angle), np.cos(start_angle)]
        )
        end_start = end - protrude_length * np.array(
            [-np.sin(end_angle), np.cos(end_angle)]
        )
        msp.add_line(start + point_ref, start_end + point_ref, dxfattribs=attrs)
        msp.add_line(end_start + point_ref, end + point_ref, dxfattribs=attrs)


def write_num_with_lines(
    msp, num, text_location, text_height, color=0, layer="NumLabel"
):
    """
    番号をポリラインで描く。layer と color は引数で指定可能。
    """

    def add(coords):
        msp.add_lwpolyline(
            text_height * coords + text_location,
            format="xy",
            close=False,
            dxfattribs={"layer": layer, "color": int(color)},
        )

    if num == "0":
        add(np.array([[0.4, 2], [0, 2], [0, 0], [0.4, 0]]) / 2)
        add(np.array([[0.6, 0], [1, 0], [1, 2], [0.6, 2]]) / 2)
    elif num == "1":
        add(np.array([[0.5, 2], [0.5, 0]]) / 2)
    elif num == "2":
        add(np.array([[0, 2], [1, 2], [1, 1], [0, 1], [0, 0], [1, 0]]) / 2)
    elif num == "3":
        add(np.array([[0, 2], [1, 2], [1, 1], [0, 1], [1, 1], [1, 0], [0, 0]]) / 2)
    elif num == "4":
        add(np.array([[0, 2], [0, 1], [1, 1], [1, 2], [1, 0]]) / 2)
    elif num == "5":
        add(np.array([[1, 2], [0, 2], [0, 1], [1, 1], [1, 0], [0, 0]]) / 2)
    elif num == "6":
        add(np.array([[1, 2], [0.6, 2]]) / 2)
        add(np.array([[0.4, 2], [0, 2], [0, 0], [0.4, 0]]) / 2)
        add(np.array([[0.6, 0], [1, 0], [1, 1], [0.6, 1]]) / 2)
        add(np.array([[0.4, 1], [0, 1]]) / 2)
    elif num == "7":
        add(np.array([[0, 1], [0, 2], [1, 2], [1, 0]]) / 2)
    elif num == "8":
        add(np.array([[0.4, 2], [0, 2], [0, 0], [0.4, 0]]) / 2)
        add(np.array([[0.6, 0], [1, 0], [1, 2], [0.6, 2]]) / 2)
        add(np.array([[0, 1], [0.4, 1]]) / 2)
        add(np.array([[0.6, 1], [1, 1]]) / 2)
    elif num == "9":
        add(np.array([[1, 1], [0.6, 1]]) / 2)
        add(np.array([[0.4, 1], [0, 1], [0, 2], [0.4, 2]]) / 2)
        add(np.array([[0.6, 2], [1, 2], [1, 0], [0.6, 0]]) / 2)
        add(np.array([[0.4, 0], [0, 0]]) / 2)
    elif num == "L":
        add(np.array([[0, 2], [0, 0], [1, 0]]) / 2)
    elif num == "T":
        add(np.array([[0, 2], [1, 2], [0.5, 2], [0.5, 0]]) / 2)
    else:
        raise ValueError("Invalid number")
