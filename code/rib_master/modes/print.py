"""印刷用リブ型紙の補助線・文字を描く。"""

import numpy as np
from ezdxf.enums import TextEntityAlignment

from ..drawing import add_line_inside_foil, find_line_intersection, rotate_points
from .context import RibDrawingContext


def draw(ctx: RibDrawingContext) -> None:
    (
        msp, geo, dat_out, point_ref, plank_thickness, stringer_arr, spar_center,
        alpha_rib, is_half, koenzai_length, carbontip_length, balsatip_length,
        diam_x, diam_z, hole_margin, chord, taper, refline_offset, do_ribset,
        ribset_line_offsets, spar_x, spar, channel_distances, config,
    ) = (
        ctx.msp, ctx.geo, ctx.dat_out, ctx.point_ref, ctx.plank_thickness, ctx.stringer_arr,
        ctx.spar_center, ctx.alpha_rib, ctx.is_half, ctx.koenzai_length,
        ctx.carbontip_length, ctx.balsatip_length, ctx.diam_x, ctx.diam_z,
        ctx.hole_margin, ctx.chord, ctx.taper, ctx.refline_offset, ctx.do_ribset,
        ctx.ribset_line_offsets, ctx.spar_x, ctx.spar, ctx.channel_distances, ctx.config,
    )
    id = ctx.rib_id
    if config.mode == "print":
        # ダミーライン
        add_line_inside_foil(msp, dat_out, (0, 0), 90, point_ref)

        if not is_half:
            # 外形（基準形状）
            rotated_outline = rotate_points(
                geo.dat_ref - spar_center, (0, 0), alpha_rib
            )
            msp.add_lwpolyline(
                rotated_outline + point_ref,
                format="xy",
                close=True,
                dxfattribs={"layer": "Layer"},
            )
            # コードライン
            rotated_chordline = rotate_points(
                np.array([[0, 0], [chord, 0]]) - spar_center, (0, 0), alpha_rib
            )
            msp.add_line(
                rotated_chordline[0] + point_ref,
                rotated_chordline[1] + point_ref,
                dxfattribs={"layer": "Layer"},
            )

        # 桁線
        intersections_center = find_line_intersection(dat_out, (0, 0), 0)
        msp.add_line(
            intersections_center[0] + point_ref,
            intersections_center[1] + point_ref,
            dxfattribs={"layer": "Layer", "linetype": "CENTER"},
        )

        # オフセット線
        if taper == "基準":
            intersections = find_line_intersection(dat_out, (refline_offset, 0), 0)
            msp.add_line(
                intersections[0] + point_ref,
                intersections[1] + point_ref,
                dxfattribs={"layer": "Layer", "linetype": "CENTER"},
            )
        if do_ribset:
            for offset in ribset_line_offsets:
                add_line_inside_foil(msp, dat_out, (offset, 0), 0, point_ref)

        # テキスト
        label_location = np.array([0.1 * chord - spar_x, 0])
        label_text = str(id)
        if taper == "基準":
            label_text += " ref"
        if spar == "端リブ":
            label_text += " end"
        label_height = 15
        info_text = str(np.round(chord * 1e3) / 1e3) + "mm"
        info_height = 10
        msp.add_text(
            label_text, height=label_height, dxfattribs={"layer": "Layer"}
        ).set_placement(
            label_location + point_ref, align=TextEntityAlignment.BOTTOM_LEFT
        )
        msp.add_text(
            info_text, height=info_height, dxfattribs={"layer": "Layer"}
        ).set_placement(
            (label_location[0], label_location[1] - 5) + point_ref,
            align=TextEntityAlignment.TOP_LEFT,
        )
