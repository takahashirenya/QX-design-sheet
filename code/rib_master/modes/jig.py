"""治具用リブ型紙のチャンネル形状・番号を描く。"""

import numpy as np

from ..drawing import add_line_inside_foil, divide_dat, find_line_intersection, write_num_with_lines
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
    if config.mode == "jig":
        if config.all_at_once:
            msp.add_lwpolyline(
                dat_out + point_ref,
                format="xy",
                close=True,
                dxfattribs={"layer": "Layer"},
            )
        if do_ribset:
            for j, offset in enumerate(ribset_line_offsets):
                intersection = find_line_intersection(dat_out, (offset, 0), 0)
                if len(intersection) == 0:
                    continue
                intersection = intersection[1]
                dat_section = divide_dat(
                    dat_out, offset - config.channel_width / 2, offset + config.channel_width / 2
                )
                if is_half and j == 1:
                    dat_section = np.array(
                        [
                            find_line_intersection(
                                dat_out, (offset - config.channel_width / 2, 0), 0
                            )[1],
                            (
                                find_line_intersection(
                                    dat_out, (offset + config.channel_width / 2, 0), 0
                                )[1]
                                if find_line_intersection(
                                    dat_out, (offset + config.channel_width / 2, 0), 0
                                ).size
                                != 0
                                else dat_out[-1]
                            ),
                        ]
                    )
                jig_points = np.vstack(
                    [
                        [[-config.jig_width / 2, 0], [-config.jig_width / 2, config.jig_height]],
                        dat_section
                        + np.array([-channel_distances[j], config.spar_height]),
                        [
                            [config.jig_width / 2, config.jig_height],
                            [config.jig_width / 2, 0],
                            [config.channel_width / 2 + config.torelance / 2, 0],
                            [config.channel_width / 2 + config.torelance / 2, config.channel_height],
                            [-config.channel_width / 2 - config.torelance / 2, config.channel_height],
                            [-config.channel_width / 2 - config.torelance / 2, 0],
                        ],
                    ]
                )
                peak_line = np.array(
                    [intersection, intersection + np.array([0, -config.protrude_length])]
                ) + np.array([-channel_distances[j], config.spar_height])

                space_between = np.array([config.jig_width * j, 0])

                if config.all_at_once:
                    add_line_inside_foil(msp, dat_out, (offset, 0), 0, point_ref)
                    jig_points += np.array([channel_distances[j], -config.spar_height])
                    peak_line += np.array([channel_distances[j], -config.spar_height])
                    space_between = np.array([0, 0])

                msp.add_lwpolyline(
                    jig_points + point_ref + space_between,
                    format="xy",
                    close=True,
                    dxfattribs={"layer": "Layer", "color": 1},
                )
                msp.add_line(
                    peak_line[0] + point_ref + space_between,
                    peak_line[1] + point_ref + space_between,
                    dxfattribs={"layer": "Layer", "color": 1},
                )

                text_location = np.array([15.0, 35.0])
                text_interval = 7.5
                text_height = 5
                if config.all_at_once:
                    text_location += np.array([channel_distances[j], -config.spar_height])
                color = 1
                write_num_with_lines(
                    msp,
                    ("L" if j == 0 else "T"),
                    text_location + point_ref + space_between,
                    text_height,
                    color,
                    layer="NumLabel",
                )
                text_location[0] += text_interval
                for digit in str(id):
                    write_num_with_lines(
                        msp,
                        digit,
                        text_location + point_ref + space_between,
                        text_height,
                        color,
                        layer="NumLabel",
                    )
                    text_location += np.array([text_interval, 0])

