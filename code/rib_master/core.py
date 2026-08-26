"""Excelの翼型データからリブ型紙を生成する中心処理をまとめる。"""

import os
from datetime import datetime

import ezdxf
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xlwings as xw
from ezdxf.addons.drawing import Frontend, RenderContext
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend

import classes.Config as cf
from classes.Geometry import GeometricalAirfoil
from .dxf_splitter import split_dxf_with_tri_key
from .excel_reader import load_generator_config, load_rib_input_data
from .modes.common import draw_common
from .modes.context import RibDrawingContext
from .modes.jig import draw as draw_jig
from .modes.lasercut import draw as draw_lasercut
from .modes.print import draw as draw_print
from .modes.stilo_lazer import draw as draw_stilo_lazer
from .drawing import (
    create_doc,
    find_line_intersection,
    nearest_next_index,
    rotate_points,
)
from . import drawing
from .presets import RibGeneratorConfig, RibSheetLayout, WING_CONFIG, WING_LAYOUT

mpl.rcParams["toolbar"] = "none"


file_name: str = ""
output_dir: str = ""


def _output_name_prefix(folder_name: object) -> str:
    """Excelのフォルダ名を出力名に使える形で返す。空欄なら従来名。"""
    name = "" if folder_name is None else str(folder_name).strip()
    if not name:
        return "rib_master"
    if name in (".", "..") or any(char in name for char in '<>:"/\\|?*'):
        raise ValueError(
            "フォルダ名には \\ / : * ? \" < > | を使えません。"
        )
    return name


def configure(config: RibGeneratorConfig, folder_name: object = None) -> None:
    """選択した翼・尾翼設定を、この実行に必要な値として反映する。"""
    drawing.configure(config)
    if not config.preview:
        mpl.use("Agg")

    global file_name, output_dir
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_prefix = _output_name_prefix(folder_name)
    if config.all_at_once:
        file_name = os.path.join(
            cf.Settings.OUTPUTS_PATH, "master", f"{output_prefix}_{config.mode}_{current_time}.dxf"
        )
    else:
        output_dir = os.path.join(
            cf.Settings.OUTPUTS_PATH, "master", f"{output_prefix}_{config.mode}_{current_time}"
        )
        os.makedirs(output_dir, exist_ok=True)

def main(
    config: RibGeneratorConfig = WING_CONFIG,
    layout: RibSheetLayout = WING_LAYOUT,
) -> None:
    """指定したシート・設定でリブ型紙を生成する。"""
    wb = xw.Book.caller()
    sht = wb.sheets[layout.sheet_name]
    config = load_generator_config(sht, config, layout)
    data = load_rib_input_data(sht, layout)
    configure(config, data.output_folder_name)

    foil1name_arr = data.foil1name_arr
    foil1rate_arr = data.foil1rate_arr
    foil2name_arr = data.foil2name_arr
    foil2rate_arr = data.foil2rate_arr
    chordlen_arr = data.chordlen_arr
    taper_arr = data.taper_arr
    spar_arr = data.spar_arr
    ishalf_arr = data.ishalf_arr
    diam_z_arr = data.diam_z_arr
    diam_x_arr = data.diam_x_arr
    spar_position_arr = data.spar_position_arr
    alpha_rib_arr = data.alpha_rib_arr
    stringer_arr = data.stringer_arr
    ribzai_thickness = data.ribzai_thickness
    plank_thickness = data.plank_thickness
    plank_start = data.plank_start
    plank_end = data.plank_end
    halfline_start = data.halfline_start
    halfline_end = data.halfline_end
    balsatip_length = data.balsatip_length
    carbontip_length = data.carbontip_length
    koenzai_length = data.koenzai_length
    ribset_line = data.ribset_line
    channel_distance = data.channel_distance
    hole_margin = data.hole_margin
    refline_offset = data.refline_offset

    total_rib_num = len(foil1name_arr)

    # 必要な翼型のdatファイルを呼び出して辞書型配列に格納
    dat_dict = {}
    foilnames = np.unique(np.concatenate((foil1name_arr, foil2name_arr)))

    for foilname in foilnames:
        name = str(foilname).strip()
        base_path = os.path.dirname(wb.fullname)
        fname = os.path.join(base_path, "Airfoil", f"{name}")
        if not os.path.isfile(fname):
            raise FileNotFoundError(f"Airfoil .dat が見つかりません: {fname}")
        dat = np.loadtxt(fname=fname, dtype="float", skiprows=1)
        dat_dict[name] = dat

    if config.all_at_once:
        doc, msp = create_doc(layer_color=0, lineweight=50)

    for i, id in enumerate(range(total_rib_num)):  # リブ番号の範囲を指定
        chord = chordlen_arr[id]
        taper = taper_arr[id]
        spar = spar_arr[id]
        is_half = ishalf_arr[id]
        diam_z = diam_z_arr[id]
        diam_x = diam_x_arr[id]
        spar_position = spar_position_arr[id]
        foil1name = foil1name_arr[id]
        foil1rate = foil1rate_arr[id]
        foil2name = foil2name_arr[id]
        foil2rate = foil2rate_arr[id]
        alpha_rib = alpha_rib_arr[id]

        do_ribset = False
        ribset_line_offsets = np.array([])
        channel_distances = np.array([])
        if spar in ("0番", "1番", "2番", "3番"):
            do_ribset = True
            ribset_line_num = {"0番": 0, "1番": 1, "2番": 2, "3番": 3}[spar]
            ribset_line_offsets = np.ravel(ribset_line[:, ribset_line_num])
            channel_distances = np.ravel(channel_distance[:, ribset_line_num])

        # 描画の基準点
        point_ref = np.array([spar_position * chord, -(100 + i * 200)])

        if not config.all_at_once:
            doc, msp = create_doc(layer_color=1, lineweight=50)
            if config.mode in ("lasercut", "stilo_lazer"):
                point_ref = np.array([spar_position * chord + 10, 200])
            elif config.mode == "jig":
                point_ref = np.array([config.jig_width / 2, 0])

        # 翼型のdatデータを取得
        dat_raw = dat_dict[foil1name] * foil1rate + dat_dict[foil2name] * foil2rate
        # 幾何値参照用オブジェクトを作成
        geo = GeometricalAirfoil(dat_raw, chord_ref=chord)
        # プランク情報を取得（未使用変数の警告抑止のため定義は維持）
        offset_arr = np.array([[plank_start, plank_end, plank_thickness]])
        # 桁中心を計算
        spar_x = spar_position * chord
        spar_center = np.array([spar_x, geo.camber(spar_x)])
        # リブの段差オフセットを定義
        offset_base = 0 if is_half else ribzai_thickness
        offset_arr = np.array([[plank_start, plank_end, plank_thickness]])
        # カーボンチップオフセット

        carbon_radius = carbontip_length
        carbontip_thickness = ribzai_thickness

        if is_half:
            carbon_radius = None
            carbontip_thickness = 0

        # リブオフセットプランクとリブ材両方オフセットしている。
        dat_offset = geo.offset_foil(
            offset_base,
            offset_arr,
            carbon_length=carbon_radius,
            carbon_depth=carbontip_thickness,
            offset_up=config.offset_up,
            offset_down=config.offset_down,
        ).copy()

        # ハーフリブ処理
        if is_half:
            half_x_start = halfline_start * geo.chord_ref
            half_x_end = halfline_end * geo.chord_ref
            half_start = (
                np.array([abs(half_x_start), geo.y(half_x_start)])
                + geo.nvec(half_x_start) * plank_thickness
            )
            half_end = np.array([abs(half_x_end), geo.y(half_x_end)])
            start_index = nearest_next_index(geo.dat_extended, half_x_start)
            end_index = nearest_next_index(geo.dat_extended, half_x_end)
            dat_out = np.vstack(
                [
                    [half_start],
                    dat_offset[start_index + 1 : end_index + 3],
                    [half_end],
                    [half_start],
                ]
            )
        else:
            dat_out = dat_offset.copy()
        # 桁中心を原点に移動＆迎角だけ回転
        dat_out = rotate_points(dat_out - spar_center, (0, 0), alpha_rib)

        # ===== 作図 =====
        drawing_context = RibDrawingContext(
            msp=msp, geo=geo, dat_out=dat_out, point_ref=point_ref,
            plank_thickness=plank_thickness, stringer_arr=stringer_arr,
            spar_center=spar_center, alpha_rib=alpha_rib, is_half=is_half,
            koenzai_length=koenzai_length, carbontip_length=carbontip_length,
            balsatip_length=balsatip_length, diam_x=diam_x, diam_z=diam_z,
            hole_margin=hole_margin, chord=chord, taper=taper,
            refline_offset=refline_offset, do_ribset=do_ribset,
            ribset_line_offsets=ribset_line_offsets,
            spar_x=spar_x, spar=spar,
            channel_distances=channel_distances,
            rib_id=id, config=config,
        )
        if config.mode in ("print", "lasercut", "stilo_lazer"):
            draw_common(drawing_context)
        if config.mode == "print":
            draw_print(drawing_context)
        elif config.mode == "lasercut":
            draw_lasercut(drawing_context)
        elif config.mode == "stilo_lazer":
            draw_stilo_lazer(drawing_context)
        elif config.mode == "jig":
            draw_jig(drawing_context)

        # ====== 保存と分割 ======
        if not config.all_at_once:
            file_name = os.path.join(output_dir, f"rib_{id}.dxf")
            doc.saveas(file_name)

            # PNG/SVG出力（非インタラクティブ）
            fig = plt.figure()
            ax = fig.add_axes([0, 0, 1, 1])
            ctx = RenderContext(doc)
            out = MatplotlibBackend(ax)
            Frontend(ctx, out).draw_layout(msp, finalize=True)
            fig.savefig(os.path.join(output_dir, f"rib_{id}.png"))
            if config.mode in ("lasercut", "jig", "stilo_lazer"):
                fig.savefig(os.path.join(output_dir, f"rib_{id}.svg"), format="svg")
            plt.close(fig)

            # --- 50%コード位置に分割が必要か？ ---
            need_split = (config.mode == "lasercut") and (chord > config.lazercutter_workspace_width)

            # 分割線（可視）は SplitMark レイヤに描く。あとで消す。
            p0 = p1 = None
            if need_split:
                x_cut_local = 0.5 * chord - spar_x
                inters = find_line_intersection(dat_out, (x_cut_local, 0.0), 0)
                if inters.shape[0] >= 2:
                    idx = np.argsort(inters[:, 1])
                    p0 = inters[idx[0]] + point_ref
                    p1 = inters[idx[-1]] + point_ref
                    try:
                        doc.layers.new(name="SplitMark", dxfattribs={"color": 3})
                    except ezdxf.DXFError:
                        pass
                    msp.add_line(p0, p1, dxfattribs={"layer": "SplitMark"})

            # 仮保存（分割ユーティリティは読み込みベース）
            doc.saveas(file_name)

            if need_split and (p0 is not None):
                x_cut_world = 0.5 * (p0[0] + p1[0])

                # 出力ファイル名
                fn_front = os.path.join(output_dir, f"rib_{id}_前縁側.dxf")
                fn_rear = os.path.join(output_dir, f"rib_{id}_後縁側.dxf")

                # 分割実行（外形だけ三角キー / その他は直線クリップ）
                split_dxf_with_tri_key(
                    src_path=file_name,
                    dst_left=fn_front,
                    dst_right=fn_rear,
                    seam_x=x_cut_world,
                    layer_name="Layer",
                    tri_depth=config.TRI_DEPTH,
                    tri_apex_pos=config.TRI_APEX_POS,
                )

                # 分割線を元DXFから削除
                for e in list(msp.query('LINE[layer=="SplitMark"]')):
                    e.destroy()
                doc.saveas(file_name)

                # 左右のPNG/SVG
                for path, suffix in ((fn_front, "前縁側"), (fn_rear, "後縁側")):
                    d = ezdxf.readfile(path)
                    ms = d.modelspace()
                    fig = plt.figure()
                    ax = fig.add_axes([0, 0, 1, 1])
                    ctx = RenderContext(d)
                    out = MatplotlibBackend(ax)
                    Frontend(ctx, out).draw_layout(ms, finalize=True)
                    fig.savefig(os.path.join(output_dir, f"rib_{id}_{suffix}.png"))
                    if config.mode == "lasercut":
                        fig.savefig(
                            os.path.join(output_dir, f"rib_{id}_{suffix}.svg"),
                            format="svg",
                        )
                    plt.close(fig)

    if config.all_at_once:
        doc.saveas(file_name)

    print("ファイルが保存されました。")

    if config.preview:
        # プレビューは可能な環境のみ（失敗しても無視）
        try:
            fig = plt.figure()
            ax = fig.add_axes([0, 0, 1, 1])
            ctx = RenderContext(doc)
            out = MatplotlibBackend(ax)
            Frontend(ctx, out).draw_layout(msp, finalize=True)
            plt.show()
        except Exception as e:
            print(f"プレビュー表示に失敗しました: {e}")
