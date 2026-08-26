"""大きなリブDXFを蟻継ぎ形状で前縁側・後縁側へ分割する。"""

import itertools

import ezdxf
import numpy as np
from ezdxf.addons.importer import Importer

def split_dxf_with_tri_key(
    src_path,
    dst_left,
    dst_right,
    seam_x,
    layer_name="Layer",
    tri_depth=6.0,
    tri_apex_pos=0.5,
):
    """
    - 最大面積の閉ポリライン(=外形)は蟻継ぎで左右分割（失敗時は垂直クリップ）。
    - その他の LWPOLYLINE は垂直半平面クリップ、LINE は直線クリップ。
    - TEXT/MTEXT/INSERT/MINSERT/DIMENSION/LEADER は x 位置で左右へ振り分け。
    - ★NumLabel レイヤは『文字全体を1グループ』として bbox 中心で対称移動コピー。
      → 23 が 32 になる問題を回避（鏡映ではなく平行移動のみ）。
    - 垂直の分割ガイド線は出力しない（非表示）。
    """
    import itertools
    import numpy as np
    import ezdxf
    from ezdxf.addons.importer import Importer

    NUM_LAYER = "NumLabel"
    eps = 1e-9

    # ---------- 入力 ----------
    src = ezdxf.readfile(src_path)
    msp = src.modelspace()

    # ---------- 出力 ----------
    # 分割後のDXFも元の生成DXFと同じAutoCAD 2000形式にする。
    docL = ezdxf.new("R2000", setup=True)
    mspL = docL.modelspace()
    docR = ezdxf.new("R2000", setup=True)
    mspR = docR.modelspace()
    # 追加：元レイヤ色を取得
    src_layer_color = 256
    try:
        src_layer_color = src.layers.get(layer_name).dxf.color
    except Exception:
        pass

    num_layer_color = 256
    try:
        num_layer_color = src.layers.get(NUM_LAYER).dxf.color
    except Exception:
        pass

    for d in (docL, docR):
        for lname, color, lw in (
            (layer_name, src_layer_color, 50),
            (NUM_LAYER, num_layer_color, 15),
        ):
            try:
                d.layers.new(name=lname, dxfattribs={"color": color, "lineweight": lw})
            except ezdxf.DXFError:
                pass

    impL = Importer(src, docL)
    impR = Importer(src, docR)

    # ---------- ユーティリティ ----------
    def _lwpoly_to_pts(e):
        pts = np.array([(v[0], v[1]) for v in e.get_points("xy")], float)
        if pts.size and not np.allclose(pts[0], pts[-1]):
            pts = np.vstack([pts, pts[0]])
        return pts

    def _poly_area_signed(pts):
        P = pts[:-1] if (len(pts) >= 2 and np.allclose(pts[0], pts[-1])) else pts
        if len(P) < 3:
            return 0.0
        s = 0.0
        for i in range(len(P)):
            x1, y1 = P[i]
            x2, y2 = P[(i + 1) % len(P)]
            s += x1 * y2 - x2 * y1
        return 0.5 * s

    # 外形とその他
    polys = [e for e in msp.query(f'LWPOLYLINE[layer=="{layer_name}"]')]
    if not polys:
        polys = [
            e
            for e in msp.query("LWPOLYLINE")
            if e.dxf.layer not in (NUM_LAYER, "SplitMark")
        ]
    outline = None
    others = []  # -> (entity, pts) を入れる
    for e in polys:
        pts = _lwpoly_to_pts(e)
        if pts.shape[0] < 3:
            continue
        if (outline is None) or (
            abs(_poly_area_signed(pts))
            > abs(_poly_area_signed(outline[1] if outline else pts))
        ):
            if outline is not None:
                others.append(outline)
            outline = (e, pts)
        else:
            others.append((e, pts))

    # seam の縦範囲を決定
    def _xcut_intersections(poly, xcut):
        P = poly[:-1] if (len(poly) >= 2 and np.allclose(poly[0], poly[-1])) else poly
        ys = []
        for i in range(len(P)):
            x1, y1 = P[i]
            x2, y2 = P[(i + 1) % len(P)]
            dx = x2 - x1
            if abs(dx) < 1e-12:
                if abs(x1 - xcut) < 1e-9:
                    ys += [y1, y2]
                continue
            t = (xcut - x1) / dx
            if (
                -1e-12 <= t <= 1 + 1e-12
                and min(x1, x2) - 1e-9 <= xcut <= max(x1, x2) + 1e-9
            ):
                ys.append(float(y1 + t * (y2 - y1)))
        if len(ys) < 2:
            return None, None
        ys.sort()
        return ys[0], ys[-1]

    if outline is not None:
        e_out, pts_out = outline
        y0, y1 = _xcut_intersections(pts_out, seam_x)
        if y0 is None:
            y0 = float(np.min(pts_out[:, 1]))
            y1 = float(np.max(pts_out[:, 1]))
    else:
        ymin, ymax = +1e18, -1e18
        for e in msp.query("LWPOLYLINE"):
            if e.dxf.layer in (NUM_LAYER, "SplitMark"):
                continue
            pts = _lwpoly_to_pts(e)
            if pts.size:
                ymin = min(ymin, float(np.min(pts[:, 1])))
                ymax = max(ymax, float(np.max(pts[:, 1])))
        y0, y1 = ymin, ymax

    # 蟻継ぎキー
    def _tri_x(y, y0, y1, xbase, depth, apex):
        if y1 <= y0:
            return xbase
        ym = y0 + (y1 - y0) * apex
        if y <= ym:
            t = 0.0 if ym == y0 else (y - y0) / (ym - y0)
            return xbase + depth * t
        else:
            t = 0.0 if y1 == ym else (y1 - y) / (y1 - ym)
            return xbase + depth * t

    def _inside_tri(p, side):
        xk = _tri_x(p[1], y0, y1, seam_x, tri_depth, tri_apex_pos)
        return (p[0] <= xk + 1e-9) if side == "left" else (p[0] >= xk - 1e-9)

    def _seg_inter_tri(p0, p1, side):
        def g(p):
            xk = _tri_x(p[1], y0, y1, seam_x, tri_depth, tri_apex_pos)
            return (p[0] - xk) if side == "right" else (xk - p[0])

        a, b = p0.copy(), p1.copy()
        fa, fb = g(a), g(b)
        if fa * fb > 0:
            return None
        for _ in range(28):
            m = 0.5 * (a + b)
            fm = g(m)
            if abs(fm) < 1e-12:
                return m
            if fa * fm <= 0:
                b, fb = m, fm
            else:
                a, fa = m, fm
        return 0.5 * (a + b)

    def _clip_closed_by_tri(poly, side):
        P = poly.copy()
        if np.allclose(P[0], P[-1]):
            P = P[:-1]
        if len(P) < 3:
            return np.zeros((0, 2))
        out = []
        S = P[-1]
        Sin = _inside_tri(S, side)
        for E in P:
            Ein = _inside_tri(E, side)
            if Sin and Ein:
                out.append(E)
            elif Sin and not Ein:
                I = _seg_inter_tri(S, E, side)
                out.append(I) if I is not None else None
            elif (not Sin) and Ein:
                I = _seg_inter_tri(S, E, side)
                out.append(I) if I is not None else None
                out.append(E)
            S, Sin = E, Ein
        if len(out) < 3:
            return np.zeros((0, 2))
        out = np.array(out, float)
        if not np.allclose(out[0], out[-1]):
            out = np.vstack([out, out[0]])
        return out

    def _clip_closed_by_vertical(poly, xcut, side):
        P = poly.copy()
        if np.allclose(P[0], P[-1]):
            P = P[:-1]
        if len(P) < 3:
            return np.zeros((0, 2))

        def inside(p):
            return (p[0] <= xcut + 1e-9) if side == "left" else (p[0] >= xcut - 1e-9)

        def inter(p0, p1):
            x1, y1 = p0
            x2, y2 = p1
            dx = x2 - x1
            if abs(dx) < 1e-12:
                return None
            t = (xcut - x1) / dx
            if t < -1e-12 or t > 1 + 1e-12:
                return None
            return np.array([xcut, y1 + t * (y2 - y1)], float)

        out = []
        S = P[-1]
        Sin = inside(S)
        for E in P:
            Ein = inside(E)
            if Sin and Ein:
                out.append(E)
            elif Sin and not Ein:
                I = inter(S, E)
                out.append(I) if I is not None else None
            elif (not Sin) and Ein:
                I = inter(S, E)
                out.append(I) if I is not None else None
                out.append(E)
            S, Sin = E, Ein
        if len(out) < 3:
            return np.zeros((0, 2))
        out = np.array(out, float)
        if not np.allclose(out[0], out[-1]):
            out = np.vstack([out, out[0]])
        return out

    def _poly_all_on_side(pts, xcut, side):
        P = pts[:-1] if (len(pts) >= 2 and np.allclose(pts[0], pts[-1])) else pts
        if len(P) == 0:
            return False
        return (
            bool(np.all(P[:, 0] <= xcut + 1e-9))
            if side == "left"
            else bool(np.all(P[:, 0] >= xcut - 1e-9))
        )

    def _col(ent):
        c = getattr(ent.dxf, "color", 256)
        return c if (c not in (0, None)) else 256

    # ---------- 1) 外形（蟻継ぎ） ----------
    if outline is not None:
        e_out, pts_out = outline
        L = _clip_closed_by_tri(pts_out, "left")
        R = _clip_closed_by_tri(pts_out, "right")
        if L.shape[0] < 3:
            L = _clip_closed_by_vertical(pts_out, seam_x, "left")
        if R.shape[0] < 3:
            R = _clip_closed_by_vertical(pts_out, seam_x, "right")
        if L.shape[0] >= 3:
            mspL.add_lwpolyline(
                L,
                format="xy",
                close=True,
                dxfattribs={"layer": layer_name, "color": _col(e_out)},
            )
        if R.shape[0] >= 3:
            mspR.add_lwpolyline(
                R,
                format="xy",
                close=True,
                dxfattribs={"layer": layer_name, "color": _col(e_out)},
            )

    # ---------- 2) NumLabel を“グループ対称移動コピー” ----------
    num_entities = list(msp.query(f'LWPOLYLINE[layer=="{NUM_LAYER}"]'))
    if num_entities:
        # グループ（全文字）の BBox を取る
        xs = []
        for e in num_entities:
            pts = np.array([(v[0], v[1]) for v in e.get_points("xy")], float)
            if pts.size:
                xs += [float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))]
        cx_group = 0.5 * (min(xs) + max(xs)) if xs else seam_x

        # どちら側に“元”があるか判定
        on_left = cx_group <= seam_x + eps
        on_right = cx_group >= seam_x - eps

        # 反対側へは “鏡映でなく”、Δx=2*(seam_x - cx_group) の**平行移動**
        dx = 2.0 * (seam_x - cx_group)

        def _translate_lwpoly(e, dx):
            c = e.copy()
            new_pts = []
            for v in c.get_points("xy"):
                new_pts.append((v[0] + dx, v[1]))
            c.set_points(new_pts, format="xy")
            return c

        # 元の配置は元の側へ、その**対称位置の複製**を反対側へ
        if on_left:
            impL.import_entities([e.copy() for e in num_entities], mspL)
            impR.import_entities([_translate_lwpoly(e, dx) for e in num_entities], mspR)
        if on_right:
            impR.import_entities([e.copy() for e in num_entities], mspR)
            impL.import_entities([_translate_lwpoly(e, dx) for e in num_entities], mspL)

    # ---------- 3) その他 LWPOLYLINE ----------
    for e_src, pts in others:
        if pts.shape[0] < 2:
            continue
        c = _col(e_src)

        if _poly_all_on_side(pts, seam_x, "left") and not _poly_all_on_side(
            pts, seam_x, "right"
        ):
            mspL.add_lwpolyline(
                pts,
                format="xy",
                close=np.allclose(pts[0], pts[-1]),
                dxfattribs={"layer": layer_name, "color": c},
            )
            continue
        if _poly_all_on_side(pts, seam_x, "right") and not _poly_all_on_side(
            pts, seam_x, "left"
        ):
            mspR.add_lwpolyline(
                pts,
                format="xy",
                close=np.allclose(pts[0], pts[-1]),
                dxfattribs={"layer": layer_name, "color": c},
            )
            continue
        lp = _clip_closed_by_vertical(pts, seam_x, "left")
        rp = _clip_closed_by_vertical(pts, seam_x, "right")
        if lp.shape[0] >= 3:
            mspL.add_lwpolyline(
                lp,
                format="xy",
                close=True,
                dxfattribs={"layer": layer_name, "color": c},
            )
        if rp.shape[0] >= 3:
            mspR.add_lwpolyline(
                rp,
                format="xy",
                close=True,
                dxfattribs={"layer": layer_name, "color": c},
            )

    # ---------- 4) LINE ----------
    def _clip_line_by_vertical(p0, p1, xcut, side):
        x0, y0 = p0
        x1, y1 = p1
        onL0 = x0 <= xcut + 1e-9
        onL1 = x1 <= xcut + 1e-9
        onR0 = x0 >= xcut - 1e-9
        onR1 = x1 >= xcut - 1e-9

        def inter():
            if abs(x1 - x0) < 1e-12:
                return None
            t = (xcut - x0) / (x1 - x0)
            y = y0 + t * (y1 - y0)
            return np.array([xcut, y], float)

        if side == "left":
            if onL0 and onL1:
                return [(p0, p1)]
            if onL0 and not onL1:
                ip = inter()
                return [(p0, ip)] if ip is not None else []
            if (not onL0) and onL1:
                ip = inter()
                return [(ip, p1)] if ip is not None else []
        else:
            if onR0 and onR1:
                return [(p0, p1)]
            if onR0 and not onR1:
                ip = inter()
                return [(p0, ip)] if ip is not None else []
            if (not onR0) and onR1:
                ip = inter()
                return [(ip, p1)] if ip is not None else []
        return []

    for e in msp.query('LINE[layer!="SplitMark"]'):
        s, t = e.dxf.start, e.dxf.end
        p0 = np.array([float(s.x), float(s.y)], float)
        p1 = np.array([float(t.x), float(t.y)], float)
        col = e.dxf.color if (e.dxf.color not in (0, None)) else 256
        for a, b in _clip_line_by_vertical(p0, p1, seam_x, "left"):
            mspL.add_line(
                tuple(a), tuple(b), dxfattribs={"layer": layer_name, "color": col}
            )
        for a, b in _clip_line_by_vertical(p0, p1, seam_x, "right"):
            mspR.add_line(
                tuple(a), tuple(b), dxfattribs={"layer": layer_name, "color": col}
            )

    # ---------- 5) TEXT/MTEXT/INSERT/MINSERT/DIMENSION/LEADER ----------
    def _clone_on_side(ent, x):
        if x <= seam_x + 1e-9:
            impL.import_entities([ent.copy()], mspL)
        if x >= seam_x - 1e-9:
            impR.import_entities([ent.copy()], mspR)

    for e in itertools.chain(
        msp.query('TEXT[layer!="SplitMark"]'), msp.query('MTEXT[layer!="SplitMark"]')
    ):
        ins = getattr(e.dxf, "insert", None)
        if ins is None:
            continue
        _clone_on_side(e, float(ins.x))

    for e in itertools.chain(
        msp.query('INSERT[layer!="SplitMark"]'),
        msp.query('MINSERT[layer!="SplitMark"]'),
    ):
        ins = getattr(e.dxf, "insert", None)
        if ins is None:
            continue
        _clone_on_side(e, float(ins.x))

    for e in msp.query('DIMENSION[layer!="SplitMark"]'):
        ins = getattr(e.dxf, "insert", None)
        if ins is None:
            impL.import_entities([e.copy()], mspL)
            impR.import_entities([e.copy()], mspR)
        else:
            _clone_on_side(e, float(ins.x))

    for e in msp.query('LEADER[layer!="SplitMark"]'):
        try:
            verts = list(e.vertices())
            if not verts:
                # 頂点無し→両方に複製（またはスキップでも可）
                impL.import_entities([e.copy()], mspL)
                impR.import_entities([e.copy()], mspR)
                continue
            _clone_on_side(e, float(verts[0].x))
        except Exception:
            pass

    # finalize & 保存
    impL.finalize()
    impR.finalize()
    docL.saveas(dst_left)
    docR.saveas(dst_right)
