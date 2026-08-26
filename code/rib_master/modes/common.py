"""印刷・レーザー出力で共通となるリブ外形を描く。"""

import numpy as np

from ..drawing import add_TEarc, add_tangedsquare, offset_closed_outline_outward
from .context import RibDrawingContext


def draw_common(ctx: RibDrawingContext) -> None:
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
    if config.mode in ("print", "lasercut", "stilo_lazer"):
        # リブ外形
        outline = dat_out
        if config.mode == "lasercut":
            # レーザーが線の中心を切るため、切断幅の半分だけ外側へ補正する。
            outline = offset_closed_outline_outward(
                dat_out, config.laser_kerf_width / 2
            )
        msp.add_lwpolyline(
            outline + point_ref,
            format="xy",
            close=True,
            dxfattribs={"layer": "Layer"},
        )

        # ストリンガー
        for stringer in stringer_arr:
            add_tangedsquare(
                msp,
                geo,
                point_ref,
                plank_thickness,
                stringer[0],
                stringer[1],
                stringer[2],
                spar_center,
                alpha_rib,
            )

        # 後縁円弧
        if not is_half:
            add_TEarc(msp, geo, point_ref, koenzai_length, spar_center, alpha_rib)
            if config.add_carbontip_arc:
                add_TEarc(msp, geo, point_ref, carbontip_length, spar_center, alpha_rib)
            add_TEarc(msp, geo, point_ref, balsatip_length, spar_center, alpha_rib)

        # 桁穴
        theta = np.linspace(0, 2 * np.pi, 300)
        if diam_x != 0:
            x = (diam_x + hole_margin) / 2 * np.cos(theta)
            y = (diam_z + hole_margin) / 2 * np.sin(theta)
            spar_hole = np.vstack([x, y]).T
            attrs = (
                {"layer": "Layer"}
                if config.mode != "stilo_lazer"
                else {"layer": "Layer", "color": 7}
            )
            msp.add_lwpolyline(
                spar_hole + point_ref, format="xy", close=True, dxfattribs=attrs
            )
