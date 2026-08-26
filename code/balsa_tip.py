import os
from datetime import datetime

import xlwings as xw
import numpy as np
import ezdxf

from LLT import FindWorkbookUpOne
import classes.Config as cf
from classes.Geometry import GeometricalAirfoil


mode = "lasercut"
all_at_once = True

# ========= 面付けパラメータ =========
LAYOUT_ENABLE = True

# 3枚(1,2,3)の回転角度 [deg]
LAYOUT_ANGLES = [-15, 165.0, -15]

# 列ピッチ（横方向の間隔）[mm]
COL_PITCH = 150.0

# 段間（縦方向の余白）[mm]
ROW_GAPS = [-20.0, 0.0]  # [gap_1to2, gap_2to3]

# リブ番号テキストの相対位置（各配置ブロックの左下原点からのオフセット）
LABEL_OFFSETS = [
    (30.0, 15.0),  # 1段目
    (70.0, 10.0),  # 2段目
    (30.0, 15.0),  # 3段目
]
LABEL_HEIGHT = 7.0

# 回転中心
ROTATE_CENTER_MODE = "bbox_center"  # or "origin"


# ========= ユーティリティ =========
def create_doc(layer_color=1, lineweight=50):
    # レーザー加工ソフトとの互換性を優先し、AutoCAD 2000 DXFで出力する。
    doc = ezdxf.new("R2000", setup=True)
    msp = doc.modelspace()
    try:
        doc.layers.new(
            name="Layer", dxfattribs={"color": layer_color, "lineweight": lineweight}
        )
    except ezdxf.DXFError:
        pass
    return doc, msp


def rotate_points(points, center, angle_degrees):
    angle_radians = np.radians(angle_degrees)
    R = np.array(
        [
            [np.cos(angle_radians), -np.sin(angle_radians)],
            [np.sin(angle_radians), np.cos(angle_radians)],
        ]
    )
    p = np.asarray(points) - np.asarray(center)
    p = np.dot(p, R)
    return p + np.asarray(center)


def move_to_origin(points):
    """最小x,yが(0,0)になるように平行移動"""
    min_xy = np.min(points, axis=0)
    return points - min_xy


def bbox(points):
    mn = np.min(points, axis=0)
    mx = np.max(points, axis=0)
    return mn, mx, (mx - mn)


def find_circle_intersections_with_index(curve, center, radius):
    out = []
    cx, cy = float(center[0]), float(center[1])
    r = float(radius)

    for i in range(len(curve) - 1):
        x1, y1 = curve[i]
        x2, y2 = curve[i + 1]

        d1 = np.hypot(x1 - cx, y1 - cy)
        d2 = np.hypot(x2 - cx, y2 - cy)

        if (d1 < r and d2 > r) or (d1 > r and d2 < r):
            t = (r - d1) / (d2 - d1 + 1e-12)
            p = np.array([(1 - t) * x1 + t * x2, (1 - t) * y1 + t * y2])
            out.append({"p": p, "seg": i, "t": float(t)})

    out.sort(key=lambda d: (d["seg"], d["t"]))
    return out


def split_polyline_at_two_intersections(curve, inters):
    i0 = inters[0]["seg"]
    p0 = inters[0]["p"]
    i1 = inters[1]["seg"]
    p1 = inters[1]["p"]

    if i0 > i1:
        i0, i1 = i1, i0
        p0, p1 = p1, p0

    middleA = curve[i0 + 1 : i1 + 2]
    partA = np.vstack([p0, middleA, p1])

    tail = curve[i1 + 1 :]
    head = curve[: i0 + 1]
    partB = np.vstack([p1, tail, head, p0])

    return partA, partB


def choose_te_side(partA, partB, te_center):
    te_center = np.asarray(te_center)
    dA = np.mean(np.linalg.norm(partA - te_center, axis=1))
    dB = np.mean(np.linalg.norm(partB - te_center, axis=1))
    return (partB, partA) if dA < dB else (partA, partB)


def bulge_between_points_on_circle(p_start, p_end, center):
    a0 = np.arctan2(p_start[1] - center[1], p_start[0] - center[0])
    a1 = np.arctan2(p_end[1] - center[1], p_end[0] - center[0])

    d = (a1 - a0) % (2 * np.pi)
    if d > np.pi:
        d -= 2 * np.pi

    return float(np.tan(d / 4.0))


def transform_shape(
    points, angle_deg, translate_xy=(0.0, 0.0), rotate_center_mode="bbox_center"
):
    """
    単独形状を回転→原点整形→平行移動
    ※ 単体使用向け
    """
    pts = np.asarray(points).copy()

    if abs(angle_deg) > 1e-9:
        if rotate_center_mode == "bbox_center":
            mn, mx, _ = bbox(pts)
            c = (mn + mx) * 0.5
        else:
            c = np.array([0.0, 0.0])
        pts = rotate_points(pts, c, angle_deg)

    pts = move_to_origin(pts)

    tx, ty = translate_xy
    pts = pts + np.array([tx, ty])
    return pts


def transform_shape_with_reference(
    points,
    ref_points,
    angle_deg,
    translate_xy=(0.0, 0.0),
    rotate_center_mode="bbox_center",
):
    """
    ref_points を基準に
      1) 回転中心決定
      2) 回転後の min_xy 決定
    を行い、points に同じ変換を適用する。
    リブ本体と補助線をズレずに一緒に動かすための関数。
    """
    pts = np.asarray(points).copy()
    ref = np.asarray(ref_points).copy()

    if abs(angle_deg) > 1e-9:
        if rotate_center_mode == "bbox_center":
            mn, mx, _ = bbox(ref)
            c = (mn + mx) * 0.5
        else:
            c = np.array([0.0, 0.0])

        pts = rotate_points(pts, c, angle_deg)
        ref = rotate_points(ref, c, angle_deg)

    min_xy = np.min(ref, axis=0)
    pts = pts - min_xy

    tx, ty = translate_xy
    pts = pts + np.array([tx, ty])
    return pts


# ========= リブ形状生成（1枚分） =========
def build_rib_shape(
    dat_dict,
    foil1,
    r1,
    foil2,
    r2,
    chord,
    spar_position,
    alpha_rib,
    balsatip_length,
    kouen_length,
):
    dat_raw = dat_dict[foil1] * float(r1) + dat_dict[foil2] * float(r2)

    geo = GeometricalAirfoil(dat_raw, chord_ref=float(chord))
    dat_out = geo.dat_ref.copy()

    te_center = np.array([geo.chord_ref, 0.0])

    # バルサチップ円との交点（TE切り欠き用）
    inters = find_circle_intersections_with_index(dat_out, te_center, balsatip_length)

    # kouen円との交点（黒線用）
    kouen_inters = find_circle_intersections_with_index(
        dat_out, te_center, kouen_length
    )

    use_arc = False
    bulge = 0.0

    # ===== TE円弧切り欠き =====
    if len(inters) >= 2:
        partA, partB = split_polyline_at_two_intersections(dat_out, inters)
        _, le_part = choose_te_side(partA, partB, te_center)
        dat_draw_raw = le_part
        bulge = bulge_between_points_on_circle(
            dat_draw_raw[-1], dat_draw_raw[0], te_center
        )
        use_arc = True
    else:
        dat_draw_raw = dat_out

    # ===== スパー位置基準でねじり回転 =====
    spar_x = float(spar_position) * float(chord)
    spar_center = np.array([spar_x, geo.camber(spar_x)])

    dat_draw_rot = rotate_points(dat_draw_raw - spar_center, (0, 0), float(alpha_rib))

    # ===== kouen黒線2点も同じ座標系へ =====
    kouen_line = None
    if len(kouen_inters) >= 2:
        p0 = kouen_inters[0]["p"]
        p1 = kouen_inters[1]["p"]
        kouen_line_rot = rotate_points(
            np.vstack([p0, p1]) - spar_center, (0, 0), float(alpha_rib)
        )
    else:
        kouen_line_rot = None

    # ===== 原点へ移動（リブ本体の min_xy を基準）=====
    min_xy = np.min(dat_draw_rot, axis=0)
    dat_draw = dat_draw_rot - min_xy

    if kouen_line_rot is not None:
        kouen_line = kouen_line_rot - min_xy

    return dat_draw, use_arc, bulge, kouen_line


# ========= メイン =========
def main():
    wb = xw.Book.caller()
    sht = wb.sheets[cf.Wing.name]

    foil1name_arr = sht.range(cf.Wing.foil1name).expand("down").value
    foil1rate_arr = sht.range(cf.Wing.foil1rate).expand("down").value
    foil2name_arr = sht.range(cf.Wing.foil2name).expand("down").value
    foil2rate_arr = sht.range(cf.Wing.foil2rate).expand("down").value
    chordlen_arr = sht.range(cf.Wing.chordlen).expand("down").value
    spar_position_arr = sht.range(cf.Wing.spar_position).expand("down").value
    alpha_rib_arr = sht.range(cf.Wing.alpha_rib).expand("down").value
    ishalf_arr = [
        item == "half" for item in sht.range(cf.Wing.ishalf).expand("down").value
    ]

    balsatip_length = float(sht.range(cf.Wing.balsatip_length).value)
    kouen_length = 20.0
    total_rib_num = len(foil1name_arr)

    dat_dict = {}
    foilnames = np.unique(np.concatenate((foil1name_arr, foil2name_arr)))
    base_path = os.path.dirname(wb.fullname)

    for foilname in foilnames:
        fname = os.path.join(base_path, "Airfoil", f"{foilname}")
        dat_dict[foilname] = np.loadtxt(fname=fname, dtype="float", skiprows=1)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(
        cf.Settings.OUTPUTS_PATH, "master", f"rib_master_{mode}_{current_time}"
    )
    os.makedirs(output_dir, exist_ok=True)

    # ===== 1ファイルに面付け =====
    doc, msp = create_doc()

    placed_index = 0
    col_cursors = {}

    for rib_id in range(total_rib_num):
        if ishalf_arr[rib_id]:
            continue

        chord = float(chordlen_arr[rib_id])
        spar_position = float(spar_position_arr[rib_id])
        alpha_rib = float(alpha_rib_arr[rib_id])

        dat_draw, use_arc, bulge, kouen_line = build_rib_shape(
            dat_dict,
            foil1name_arr[rib_id],
            foil1rate_arr[rib_id],
            foil2name_arr[rib_id],
            foil2rate_arr[rib_id],
            chord,
            spar_position,
            alpha_rib,
            balsatip_length,
            kouen_length,
        )

        x_offset = 0.0
        y_offset = 0.0
        angle = 0.0

        if not LAYOUT_ENABLE:
            placed_pts = dat_draw.copy()
            placed_kouen = kouen_line.copy() if kouen_line is not None else None
            x0, y0 = 0.0, 0.0
        else:
            # ===== 3枚で1列 =====
            col = placed_index // 3
            row = placed_index % 3

            angle = float(LAYOUT_ANGLES[row])

            # 列カーソル初期化
            if col not in col_cursors:
                col_cursors[col] = 0.0

            # リブ本体を基準に回転→原点整形
            rotated_pts = transform_shape_with_reference(
                dat_draw,
                ref_points=dat_draw,
                angle_deg=angle,
                translate_xy=(0.0, 0.0),
                rotate_center_mode=ROTATE_CENTER_MODE,
            )

            # 同じ基準で kouen 黒線も変換
            placed_kouen_local = None
            if kouen_line is not None:
                placed_kouen_local = transform_shape_with_reference(
                    kouen_line,
                    ref_points=dat_draw,
                    angle_deg=angle,
                    translate_xy=(0.0, 0.0),
                    rotate_center_mode=ROTATE_CENTER_MODE,
                )

            y_cursor = col_cursors[col]

            x_offset = float(col) * float(COL_PITCH)
            y_offset = -float(y_cursor)

            placed_pts = rotated_pts + np.array([x_offset, y_offset])

            if placed_kouen_local is not None:
                placed_kouen = placed_kouen_local + np.array([x_offset, y_offset])
            else:
                placed_kouen = None

            # 次段のためのカーソル更新
            _, _, size = bbox(rotated_pts)

            if row == 0:
                gap = float(ROW_GAPS[0])
            elif row == 1:
                gap = float(ROW_GAPS[1])
            else:
                gap = 0.0

            col_cursors[col] = y_cursor + float(size[1]) + gap

            x0, y0 = x_offset, y_offset

        # ===== DXFへ描画（リブ本体）=====
        if use_arc:
            verts = [(x, y, 0.0) for x, y in placed_pts]
            xL, yL, _ = verts[-1]
            verts[-1] = (xL, yL, bulge)
            msp.add_lwpolyline(verts, format="xyb", close=True, dxfattribs={"color": 1})
        else:
            msp.add_lwpolyline(
                placed_pts, format="xy", close=False, dxfattribs={"color": 1}
            )

        # ===== DXFへ描画（kouen黒線）=====
        if placed_kouen is not None and len(placed_kouen) == 2:
            msp.add_line(
                (float(placed_kouen[0][0]), float(placed_kouen[0][1])),
                (float(placed_kouen[1][0]), float(placed_kouen[1][1])),
                dxfattribs={"color": 7},  # 黒
            )

        # ===== リブ番号テキスト =====
        if LAYOUT_ENABLE:
            row = placed_index % 3
            lx, ly = LABEL_OFFSETS[row]
        else:
            lx, ly = LABEL_OFFSETS[0]

        msp.add_text(
            f"{rib_id}", dxfattribs={"height": float(LABEL_HEIGHT)}
        ).set_placement((float(x0) + float(lx), float(y0) + float(ly)))

        placed_index += 1

    out_path = os.path.join(output_dir, f"ribs_tip_{mode}.dxf")
    doc.saveas(out_path)
    print("保存完了:", out_path)


if __name__ == "__main__":
    wb_path = FindWorkbookUpOne("*.xlsm")
    wb = xw.Book(str(wb_path))
    wb.set_mock_caller()
    main()
