"""Stiloレーザー用リブ型紙の白線・番号を描く。"""

import numpy as np

from ..drawing import add_line_inside_foil, rotate_points, write_num_with_lines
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
    if config.mode == "stilo_lazer":
        add_line_inside_foil(
            msp, dat_out, (0, 0), 90, point_ref, 2, 2, peephole=True
        )
        add_line_inside_foil(
            msp,
            dat_out,
            rotate_points(np.array([0, -spar_center[1]]), (0, 0), alpha_rib),
            90 - alpha_rib,
            point_ref,
            2,
            2,
        )
        # 桁線（白=7）
        for a, b in (
            (
                np.array([0, (diam_z + hole_margin) / 2]),
                np.array([0, (diam_z + hole_margin) / 2 + config.protrude_length]),
            ),
            (
                np.array([0, -(diam_z + hole_margin) / 2]),
                np.array([0, -(diam_z + hole_margin) / 2 - config.protrude_length]),
            ),
            (
                np.array([(diam_x + hole_margin) / 2, 0]),
                np.array([(diam_x + hole_margin) / 2 + config.protrude_length, 0]),
            ),
            (
                np.array([-(diam_x + hole_margin) / 2, 0]),
                np.array([-(diam_x + hole_margin) / 2 - config.protrude_length, 0]),
            ),
        ):
            msp.add_line(
                a + point_ref,
                b + point_ref,
                dxfattribs={"layer": "Layer", "color": 7},
            )
        if do_ribset:
            for offset in ribset_line_offsets:
                add_line_inside_foil(
                    msp, dat_out, (offset, 0), 0, point_ref, 2, 2, peephole=True
                )
        # 番号（白=7）
        text_location = np.array([0.25 * chord - spar_x, 0])
        text_interval = 7.5
        text_height = 10
        for digit in str(id):
            write_num_with_lines(
                msp,
                digit,
                text_location + point_ref,
                text_height,
                color=7,
                layer="NumLabel",
            )
            text_location += np.array([text_interval, 0])
