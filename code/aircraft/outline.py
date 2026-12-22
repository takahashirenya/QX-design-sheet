"""他のソフトに渡す機体形状（XFLR5・Fusion 360・三面図）を作る。

VBA「XFLR5出力」「ExportWing」「ExportTail」「ExportFin」と、三面図シートの移植。
"""

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------- XFLR5


@dataclass(frozen=True)
class XflrSection:
    """XFLR5に渡す翼の断面。長さは [m]、角度は [deg]。"""

    y: float
    z: float
    chord: float
    offset: float  # 前縁の位置。後方が正
    twist: float
    foil: str
    span_panels: int  # 次の断面までの翼幅方向の分割数


def xflr5_wing(name, sections, chord_panels):
    """XFLR5で読み込む翼のファイル（.xwimp）の中身を作る。"""
    lines = [f"{name}.xwimp"]
    dihedral = 0.0
    for i, section in enumerate(sections):
        if i + 1 < len(sections) and sections[i + 1].y != section.y:
            after = sections[i + 1]
            dihedral = math.degrees(
                math.atan((after.z - section.z) / (after.y - section.y))
            )
        # 翼端や、長さ0の区間では、1つ前の上反角を使う
        numbers = (section.y, section.chord, section.offset, dihedral, section.twist)
        counts = (chord_panels, section.span_panels, 0, 0)  # 0 は等間隔の分割
        fields = [f"{v:.3f}" for v in numbers] + [f" {n}" for n in counts]
        lines.append(" ".join(fields + [section.foil] * 2) + " ")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- Fusion 360


def _scaled_airfoil(airfoil, chord):
    """翼型を前縁が0、後縁が chord になるように拡大する。airfoil の列は (x, z)。"""
    points = np.asarray(airfoil, dtype=float)
    x = points[:, 0]
    scale = chord / (x.max() - x.min())
    return (points - np.array([x.min(), 0.0])) * scale


def lifting_surface_sections(
    airfoils,
    chord,
    spar_position,
    thickness,
    y,
    z,
    incidence,
    dihedral=None,
    x=0.0,
):
    """主翼・水平尾翼のリブごとの輪郭を、機体に付いた向きで並べる。

    長さの単位は入力のまま（x 後方、y 右翼側、z 上方が正）。角度は [deg]。
    airfoils: 形は (リブ, 点, 2)。リブごとに配合したあとの翼型
    thickness: 翼厚比。全リブで同じ値か、リブごとの値。桁の中心が基準の高さに来るよう、コード長×翼厚比の半分だけ下げる
    x: 桁の位置
    戻り値の形は (リブ, 点, xyz)。
    """
    if dihedral is None:
        dihedral = np.zeros(len(chord))
    thickness = np.broadcast_to(thickness, np.shape(chord))
    sections = []
    for i, airfoil in enumerate(airfoils):
        points = _scaled_airfoil(airfoil, chord[i])
        points[:, 0] -= chord[i] * spar_position
        # 頭上げの向きに、桁を中心に回す
        cos, sin = _cos_sin(incidence[i])
        along = points[:, 0] * cos + points[:, 1] * sin
        up = -points[:, 0] * sin + points[:, 1] * cos
        # 上反角だけ、機体の前後軸まわりに回す
        cos, sin = _cos_sin(dihedral[i])
        height = z[i] - chord[i] * thickness[i] * 0.5
        sections.append(np.stack([along + x, y[i] - up * sin, up * cos + height], axis=1))
    return np.array(sections)


def fin_sections(airfoil, chord, leading_edge, z, x):
    """垂直尾翼のリブごとの輪郭。leading_edge は桁から前縁までの距離（前方が正）。"""
    sections = []
    for c, front, height in zip(chord, leading_edge, z):
        points = _scaled_airfoil(airfoil, c)
        sections.append(
            np.column_stack(
                [points[:, 0] - front + x, points[:, 1], np.full(len(points), height)]
            )
        )
    return np.array(sections)


def _cos_sin(degree):
    angle = math.radians(degree)
    return math.cos(angle), math.sin(angle)


def write_sections(sections, prefix, folder, step=5):
    """リブごとに Wing_0000.csv のような座標ファイルを書き出し、パスを返す。

    Fusion 360 で滑らかな線にするため、座標点は step 個おきに間引く。
    """
    paths = []
    for i, points in enumerate(sections):
        path = folder / f"{prefix}_{i:04d}.csv"
        np.savetxt(path, points[::step], delimiter=",", fmt="%.10g")
        paths.append(path)
    return paths


# ---------------------------------------------------------------- 三面図


def _mirror(points):
    return points * np.array([1.0, -1.0, 1.0])


def _edges(edges, spar, y, z):
    """前縁・後縁・桁の線を、x 前方の座標で並べる。"""
    names = ("前縁", "後縁", "桁")
    lines = (*edges, np.zeros(len(y)))
    return {
        name: np.column_stack([line - spar, y, z])
        for name, line in zip(names, lines)
    }


def three_view(wing, tail, fin, body, cowl_side, cowl_top, tail_arm, fin_arm, tail_height):
    """三面図に描く線を {名前: (点, xyz)} で返す [m]。

    x は前方、y は右翼側、z は上方が正。原点は主翼の桁の中心。
    wing: (前縁, 後縁, y, z)。前縁と後縁は桁からの距離で、前方が正
    tail: (前縁, 後縁, y)、fin: (前縁, 後縁, z)
    body: 胴体の (x, 半幅, z)。x は後方が正
    cowl_side, cowl_top: カウルの側面と上面の輪郭 (点, xyz)
    """
    lines = {}
    surfaces = {
        "主翼": _edges(wing[:2], 0.0, wing[2], wing[3]),
        "水平尾翼": _edges(
            tail[:2], tail_arm, tail[2], np.full(len(tail[2]), tail_height)
        ),
    }
    for surface, edges in surfaces.items():
        for name, points in edges.items():
            lines[f"{surface}{name} 右"] = points
            lines[f"{surface}{name} 左"] = _mirror(points)
        # 翼端は、前縁と後縁の最後の点を結ぶ
        tip = np.array([edges["前縁"][-1], edges["後縁"][-1]])
        lines[f"{surface}翼端 右"], lines[f"{surface}翼端 左"] = tip, _mirror(tip)

    edges = _edges(fin[:2], fin_arm, np.zeros(len(fin[2])), fin[2])
    lines["垂直尾翼前縁"], lines["垂直尾翼後縁"] = edges["前縁"], edges["後縁"]
    for name, i in (("下端", 0), ("上端", -1)):
        lines[f"垂直尾翼{name}"] = np.array([edges["前縁"][i], edges["後縁"][i]])

    right = np.column_stack([-body[0], body[1], body[2]])
    lines["胴体 右"], lines["胴体 左"] = right, _mirror(right)
    lines["カウル側面"], lines["カウル上面"] = cowl_side, cowl_top
    return lines
