"""
翼型datを配合→コード長反映→TE円弧切り欠き→DXF出力
最後に原点へ移動し、原点にリブ番号を追加する
halfにしたらバルサチップを作らない。

==== 追加仕様（面付け）====
・3枚で1列（縦3段）
・1段目：指定角度 angs[0]
・2段目：指定角度 angs[1]（デフォルト180°）
・3段目：指定角度 angs[2]
・列ごとに横方向へ col_pitch mm ずらす
・縦方向の段間は row_gap mm（バウンディングボックス + row_gapで自動積み）
・角度と隙間（col_pitch / row_gap）をパラメータで変更可能
"""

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

# ========= 面付けパラメータ ========= 頑張ってずらしてちょっとずついいところを探してね（笑)
LAYOUT_ENABLE = True

# 3枚(1,2,3)の回転角度 [deg]
LAYOUT_ANGLES = [-15, 165.0, -15]

# 列ピッチ（横方向の間隔）[mm]   ←「120mmあけながら横にずらす」
COL_PITCH = 150.0

# 段間（縦方向の余白）[mm]
ROW_GAPS = [-20.0, 0.0]  # [gap_1to2, gap_2to3]

# リブ番号テキストの相対位置（各配置ブロックの左下原点からのオフセット）
LABEL_OFFSETS = [
    (30.0, 15.0),  # 1段目
    (70.0, 10.0),  # 2段目（必要なら別値に）
    (30.0, 15.0),  # 3段目
]
LABEL_HEIGHT = 7.0

# 回転中心： "bbox_center" 推奨（原点回転だと形が暴れやすい）
ROTATE_CENTER_MODE = "bbox_center"  # or "origin"


# ========= ユーティリティ =========
def create_doc(layer_color=1, lineweight=50):
    doc = ezdxf.new("R2007", setup=True)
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
    p = points - center
    p = np.dot(p, R)
    return p + center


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
    pts = np.asarray(points).copy()

    if abs(angle_deg) > 1e-9:
        if rotate_center_mode == "bbox_center":
            mn, mx, _ = bbox(pts)
            c = (mn + mx) * 0.5
        else:
            c = np.array([0.0, 0.0])
        pts = rotate_points(pts, c, angle_deg)

    # 回転後、形状を(0,0)基準に整えてから配置する方が管理が楽
    pts = move_to_origin(pts)

    tx, ty = translate_xy
    pts = pts + np.array([tx, ty])
    return pts


# ========= リブ形状生成（1枚分） =========
def build_rib_shape(
    dat_dict, foil1, r1, foil2, r2, chord, spar_position, alpha_rib, balsatip_length
):
    dat_raw = dat_dict[foil1] * float(r1) + dat_dict[foil2] * float(r2)

    geo = GeometricalAirfoil(dat_raw, chord_ref=float(chord))
    dat_out = geo.dat_ref.copy()

    te_center = np.array([geo.chord_ref, 0.0])
    inters = find_circle_intersections_with_index(dat_out, te_center, balsatip_length)

    use_arc = False
    bulge = 0.0
    if len(inters) >= 2:
        partA, partB = split_polyline_at_two_intersections(dat_out, inters)
        _, le_part = choose_te_side(partA, partB, te_center)
        dat_draw = le_part
        bulge = bulge_between_points_on_circle(dat_draw[-1], dat_draw[0], te_center)
        use_arc = True
    else:
        dat_draw = dat_out

    spar_x = float(spar_position) * float(chord)
    spar_center = np.array([spar_x, geo.camber(spar_x)])
    dat_draw = rotate_points(dat_draw - spar_center, (0, 0), float(alpha_rib))

    # ★ 原点へ移動（この時点の原点は「リブ単体の最小(x,y)」）
    dat_draw = move_to_origin(dat_draw)

    return dat_draw, use_arc, bulge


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

    # ===== ここから「1ファイルに面付け」 =====
    doc, msp = create_doc()

    # 面付けの列インデックス（halfは飛ばすので、連番で詰める）
    placed_index = 0

    for rib_id in range(total_rib_num):
        if ishalf_arr[rib_id]:
            continue

        chord = float(chordlen_arr[rib_id])
        spar_position = float(spar_position_arr[rib_id])
        alpha_rib = float(alpha_rib_arr[rib_id])

        dat_draw, use_arc, bulge = build_rib_shape(
            dat_dict,
            foil1name_arr[rib_id],
            foil1rate_arr[rib_id],
            foil2name_arr[rib_id],
            foil2rate_arr[rib_id],
            chord,
            spar_position,
            alpha_rib,
            balsatip_length,
        )

        if not LAYOUT_ENABLE:
            # 旧仕様：単体配置（原点基準）
            placed_pts = dat_draw
            x0, y0 = 0.0, 0.0
        else:
            # ===== 3枚で1列：どの段か決める =====
            col = placed_index // 3  # 0,1,2,...（横方向）
            row = placed_index % 3  # 0:上 1:中 2:下

            angle = float(LAYOUT_ANGLES[row])

            # 回転→原点整形（minを0へ）まで済ませた形状を作る
            rotated_pts = transform_shape(
                dat_draw,
                angle_deg=angle,
                translate_xy=(0.0, 0.0),
                rotate_center_mode=ROTATE_CENTER_MODE,
            )

            # その段の高さを元に、縦に積む（上から下へ）
            # 1段目を y=0 に置き、2段目/3段目を下へ
            # ※列内のyオフセットは「その列の過去段の高さ」を積算して決める
            #   そのため、列ごとに段高さが違っても詰めて置ける
            #   => row==0のときは列開始なので cursor reset
            if row == 0:
                y_cursor_by_col = 0.0
                # 列ごとに保持する辞書
                # （colが進むたびに独立させる）
                if "col_cursors" not in locals():
                    col_cursors = {}
                col_cursors[col] = 0.0

            # 現在列のyカーソル
            y_cursor = col_cursors.get(col, 0.0)

            # 配置オフセット決定
            x_offset = float(col) * float(COL_PITCH)
            y_offset = -float(y_cursor)  # 下へ伸ばす

            placed_pts = rotated_pts + np.array([x_offset, y_offset])

            # 次段のためにカーソル更新（回転後bbox高さ + ROW_GAP）
            _, _, size = bbox(rotated_pts)
            # 次段のためにカーソル更新（回転後bbox高さ + 段間）
            gap = 0.0
            if row == 0:
                gap = float(ROW_GAPS[0])  # 1段目→2段目
            elif row == 1:
                gap = float(ROW_GAPS[1])  # 2段目→3段目
            else:
                gap = 0.0  # 3段目の次は列が変わるので不要

            col_cursors[col] = y_cursor + float(size[1]) + gap

        x0, y0 = x_offset, y_offset

        # ===== DXFへ描画 =====
        if use_arc:
            verts = [(x, y, 0.0) for x, y in placed_pts]
            # 最終頂点にbulge（最終→先頭の円弧）
            xL, yL, _ = verts[-1]
            verts[-1] = (xL, yL, bulge)
            msp.add_lwpolyline(verts, format="xyb", close=True, dxfattribs={"color": 1})
        else:
            msp.add_lwpolyline(
                placed_pts, format="xy", close=False, dxfattribs={"color": 1}
            )

        # ===== リブ番号テキスト =====
        if LAYOUT_ENABLE:
            row = placed_index % 3
            lx, ly = LABEL_OFFSETS[row]
        else:
            lx, ly = LABEL_OFFSETS[0]  # 面付けしない時は1段目設定を使う

        msp.add_text(
            f"{rib_id}", dxfattribs={"height": float(LABEL_HEIGHT)}
        ).set_placement((float(x0) + float(lx), float(y0) + float(ly)))

        placed_index += 1

    out_path = os.path.join(output_dir, f"ribs_nested_{mode}.dxf")
    doc.saveas(out_path)
    print("保存完了:", out_path)


if __name__ == "__main__":
    wb_path = FindWorkbookUpOne("*.xlsm")
    wb = xw.Book(str(wb_path))
    wb.set_mock_caller()
    main()
