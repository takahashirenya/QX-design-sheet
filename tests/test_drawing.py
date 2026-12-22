"""型紙・図面用の出力の確認。保存値がないものは、VBAを1行ずつ書き写した計算と比べる。"""

import math

import numpy as np
import pytest

from aircraft.airfoil_shape import airfoil_shape, fit_camber, read_coordinates
from aircraft.cowl import CowlSpec, cowl_frames, fusion_frames
from aircraft.mandrel import MandrelTaper, SparEnds, mandrel_table, write_mandrel_csv
from aircraft.outline import (
    XflrSection,
    fin_sections,
    lifting_surface_sections,
    write_sections,
    xflr5_wing,
)
from aircraft.prepreg import (
    CutSettings,
    PlyLayout,
    SparMandrel,
    cut_lines,
    ply_widths,
    write_cut_sheets,
)

# ---------------------------------------------------------------- プリプレグ

MANDREL = SparMandrel(length=3000.0, root=(40.0, 50.0), tip=(30.0, 36.0))
SETTINGS = CutSettings(overlap_axial=20.0, overlap_around=10.0, sheet_width=1000.0)


def _cut_lines_like_vba(theta, br, bt, div_l, length, overlap, sheet):
    """VBA「プリプレグカットシート出力」の書き写し。角度ごとの点の並びを返す。"""
    data, count = {}, {}
    for angle, b1, b2, div in zip(theta, br, bt, div_l):
        points = data.setdefault(angle, [[0.0, 0.0] for _ in range(1001)])
        n = count.setdefault(angle, 0)
        delta = math.atan((b1 - b2) / (2.0 * length))
        x, y = np.zeros((2, 5 * div + 13))
        x[0], y[0] = points[n]
        if angle == 0.0:
            x[1], y[1] = x[0] + length, y[0] - length * math.tan(delta)
            x[2], y[2] = x[1], y[1] - b2
            x[3], y[3] = x[0], y[0] - b1
            x[4], y[4] = x[0], y[0]
            x[5], y[5] = x[3], y[3]
            x[6], y[6] = x[5] + length, y[5] + length * math.tan(delta)
            x[7], y[7] = x[6], y[6] - b1
            x[8], y[8] = x[5], y[5] - b2
            x[9], y[9] = x[5], y[5]
            x[10], y[10] = x[8], y[8]
            tmp = max(y[1] - points[n - 3][1], 0.0) if n > 0 else 0.0
            tmp_length = 0.0
            if abs(y[7]) > sheet:
                tmp, tmp_length = -tmp - y[0], length
            else:
                tmp = -tmp
            last = 10
            x, y = x + tmp_length, y + tmp
        else:
            pn = angle / abs(angle)
            across = sheet / math.sin(abs(angle))
            x[1], y[1] = x[0] - sheet / math.tan(angle - delta * pn), y[0] + sheet
            x[3] = (
                x[0]
                - (b1 * math.cos(angle)) / math.tan(angle - delta * pn)
                - b1 * math.sin(angle)
            )
            y[3] = y[0]
            x[2], y[2] = x[3] - sheet / math.tan(angle + delta * pn), y[3] + sheet
            x[4], y[4] = x[0], y[0]
            x[5], y[5] = x[3], y[3]
            covered = across - b1 / (2.0 * math.tan(abs(angle)))
            for j in range(1, div):
                covered -= overlap
                if j % 2 == 1:
                    tmp = b1 - 2.0 * math.tan(delta) * (covered + across)
                    phi, psi = angle + delta * pn, angle - delta * pn
                else:
                    tmp = b1 - 2.0 * math.tan(delta) * covered
                    phi, psi = angle - delta * pn, angle + delta * pn
                k = 5 * j
                x[k + 1], y[k + 1] = x[k] - sheet / math.tan(phi), y[k] + sheet
                x[k + 3] = (
                    x[k]
                    - (tmp * math.cos(angle))
                    / 2.0
                    * (1.0 / math.tan(phi) + 1.0 / math.tan(psi))
                    - tmp * math.sin(angle)
                )
                y[k + 3] = y[k]
                x[k + 2] = x[k + 3] - sheet / math.tan(psi)
                y[k + 2] = y[k + 3] + sheet
                x[k + 4], y[k + 4] = x[k], y[k]
                x[k + 5], y[k + 5] = x[k + 3], y[k + 3]
                covered += across
            if div - (1 % 2) == 1:  # VBAの優先順位のまま
                phi = (covered - length) * -math.cos(angle) * pn
                psi = (covered - length) * math.sin(angle) * pn
            else:
                phi = (length - (covered - across)) * -math.cos(angle) * pn
                psi = (length - (covered - across)) * math.sin(angle) * pn
            k, m = 5 * div, 5 * (div - 1)
            x[k + 1] = (x[m + 5] + x[m]) / 2.0 + phi - b2 / 2.0 * math.sin(angle)
            y[k + 1] = (y[m + 5] + y[m]) / 2.0 + psi - b2 / 2.0 * math.cos(angle)
            x[k + 2] = x[k + 1] + b2 * math.sin(angle)
            y[k + 2] = y[k + 1] + b2 * math.cos(angle)
            x[k + 3], y[k + 3] = x[m], y[m]
            x[k + 4], y[k + 4] = x[5], y[5]
            x[k + 5] = x[k + 4] + b1 * math.sin(angle)
            y[k + 5] = y[k + 4] + b1 * math.cos(angle)
            x[k + 6], y[k + 6] = x[0], y[0]
            x[k + 7], y[k + 7] = x[m + 5], y[m + 5]
            last = k + 7
        for j in range(last + 1):
            points[n + j] = [x[j], y[j]]
        count[angle] = n + last
    return {a: np.array(points[: count[a] + 1]) for a, points in data.items()}


def test_cut_lines_match_a_transcription_of_the_vba():
    pieces = {45.0: 3, -45.0: 2, 80.0: 4, 0.0: 1}
    angles = [80.0, 45.0, -45.0, 0.0, 0.0, 45.0, 0.0, 0.0, -45.0, 80.0]
    plies = [PlyLayout(a, False, 1, pieces[a]) for a in angles]
    widths = ply_widths(MANDREL, plies, 0.125, SETTINGS)
    expected = _cut_lines_like_vba(
        [math.radians(a) for a in angles],
        widths.width_root,
        widths.width_tip,
        [pieces[a] for a in angles],
        MANDREL.length,
        SETTINGS.overlap_axial,
        SETTINGS.sheet_width,
    )
    result = cut_lines(MANDREL, plies, widths, SETTINGS)
    assert list(result) == [80.0, 45.0, -45.0, 0.0]
    for angle, points in result.items():
        np.testing.assert_allclose(points, expected[math.radians(angle)], atol=1e-7)


def test_ply_width_is_the_perimeter_plus_overlap(tmp_path):
    circle = SparMandrel(length=1000.0, root=(50.0, 50.0), tip=(50.0, 50.0))
    plies = [PlyLayout(45.0, False, 1), PlyLayout(0.0, True, 1), PlyLayout(0.0, False, 2)]
    widths = ply_widths(circle, plies, 0.1, SETTINGS)
    assert widths.perimeter_root[0] == pytest.approx(2.0 * math.pi * 50.1, rel=1e-4)
    # オビは上下に分かれるので、半周より狭い
    assert 0.0 < widths.width_root[1] < math.pi * 50.3
    assert widths.width_root[2] == widths.perimeter_root[2] / 2.0 + 10.0
    paths = write_cut_sheets(cut_lines(circle, plies, widths, SETTINGS), tmp_path)
    assert {p.name for p in paths} == {
        "PrepregCutSheet_45deg.txt",
        "PrepregCutSheet_0deg.txt",
    }


# ---------------------------------------------------------------- マンドレル


def test_mandrels_cover_the_spar_and_are_written_for_the_gcode_tool(tmp_path):
    taper = MandrelTaper(positions=(100.0, 1100.0), radii=((50.0, 60.0), (40.0, 45.0)))
    ends = SparEnds(finished=(100.0, 1100.0), trim=(10.0, 20.0), margin=(30.0, 40.0))
    np.testing.assert_allclose(
        ends.stations(), [60.0, 90.0, 100.0, 1100.0, 1120.0, 1160.0]
    )
    table = mandrel_table(taper, ends, length=500.0, count=3, tenon=50.0)
    np.testing.assert_allclose(table.start, [60.0, 510.0, 960.0])
    np.testing.assert_allclose(taper.radius(1100.0), [40.0, 45.0])

    paths = write_mandrel_csv(table, "QX", "body", tmp_path, separator="-")
    assert [p.name for p in paths] == [f"QX_body_{i}_ellipse.csv" for i in (1, 2, 3)]
    header, row = paths[0].read_text(encoding="cp932").splitlines()
    assert header == "名前,太端縦軸,太端横軸,細端縦軸,細端横軸"
    name, *values = row.split(",")
    assert name == "body-1"
    expected = 100.0 * np.concatenate([taper.radius(60.0), taper.radius(560.0)])
    np.testing.assert_allclose([float(v) for v in values], expected)


# ---------------------------------------------------------------- XFLR5・Fusion


def test_xflr5_file():
    sections = [
        XflrSection(0.0, 0.0, 1.0, -0.4, 3.0, "A", 10),
        XflrSection(2.0, 0.0, 1.0, -0.4, 3.0, "A", 0),
        XflrSection(2.0, 0.0, 1.0, -0.4, 3.0, "A", 5),
        XflrSection(3.0, 1.0, 0.5, -0.2, 1.0, "B", 0),
    ]
    lines = xflr5_wing("wing", sections, chord_panels=1).splitlines()
    assert lines[0] == "wing.xwimp"
    assert lines[1] == "0.000 1.000 -0.400 0.000 3.000  1  10  0  0 A A "
    # 長さ0の区間は前の区間の上反角、翼端は最後の区間の上反角になる
    dihedrals = [float(line.split()[3]) for line in lines[1:]]
    assert dihedrals == [0.0, 0.0, 45.0, 45.0]


def test_wing_sections_are_placed_around_the_spar(tmp_path):
    airfoil = np.array([[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1], [1.0, 0.0]])
    common = {
        "airfoils": [airfoil],
        "chord": np.array([200.0]),
        "spar_position": 0.25,
        "thickness": 0.2,
        "y": np.array([300.0]),
        "z": np.array([10.0]),
    }
    flat = lifting_surface_sections(incidence=[0.0], **common)[0]
    np.testing.assert_allclose(flat[2], [-50.0, 300.0, -10.0])
    np.testing.assert_allclose(flat[0], [150.0, 300.0, -10.0])
    pitched = lifting_surface_sections(incidence=[5.0], **common)[0]
    assert pitched[2, 2] > flat[2, 2] and pitched[0, 2] < flat[0, 2]  # 頭上げ
    rolled = lifting_surface_sections(incidence=[0.0], dihedral=[10.0], **common)[0]
    assert rolled[1, 1] < 300.0 < rolled[3, 1]  # 上面が内側へ傾く

    fin = fin_sections(airfoil, [100.0], [30.0], [40.0], x=380.0)[0]
    np.testing.assert_allclose(fin[2], [350.0, 0.0, 40.0])
    paths = write_sections(np.array([flat, flat]), "Wing", tmp_path, step=2)
    assert [p.name for p in paths] == ["Wing_0000.csv", "Wing_0001.csv"]
    assert np.loadtxt(paths[0], delimiter=",").shape == (3, 3)


def test_fusion_frames_are_closed_and_level_behind_the_highest_frame():
    angle = np.linspace(0.0, 2.0 * math.pi, 81)
    ellipse = np.stack([0.5 + 0.5 * np.cos(angle), 0.1 * np.sin(angle)], axis=1)
    ellipse[0] = ellipse[-1] = [1.0, 0.0]
    spec = CowlSpec(ellipse, ellipse, 3.0, (0.0, 0.0, 0.0), 0.0, 9, 6)
    result = cowl_frames(spec)
    loops = fusion_frames(result)
    np.testing.assert_allclose(loops[:, 0], loops[:, -1])
    top = loops[:, 0, 2]
    highest = int(np.argmax(result.frames[:, 0, 2]))
    np.testing.assert_allclose(top[: highest + 1], top[highest])
    np.testing.assert_allclose(
        loops[highest:, : result.frames.shape[1]], result.frames[highest:] * 100.0
    )


# ---------------------------------------------------------------- 翼型


def test_airfoil_shape_of_a_symmetric_double_wedge(tmp_path):
    x = np.linspace(1.0, 0.0, 51)
    z = 0.1 * np.minimum(x, 1.0 - x)
    upper, lower = np.stack([x, z], axis=1), np.stack([x, -z], axis=1)[-2::-1]
    points = np.vstack([upper, lower])
    shape = airfoil_shape(points, 0.5, 0.3, spar_position=0.49)
    side = math.hypot(0.5, 0.05)
    assert shape.perimeter == pytest.approx(4.0 * side)
    assert shape.plank_length == pytest.approx(1.6 * side)
    assert shape.cap_length == pytest.approx(2.4 * side)
    assert shape.area == pytest.approx(0.05, rel=1e-2)
    assert shape.thickness == pytest.approx(10.0)
    np.testing.assert_allclose(shape.camber_z, 0.0, atol=1e-15)
    np.testing.assert_allclose(fit_camber(shape), 0.0, atol=1e-12)

    path = tmp_path / "wedge.dat"
    path.write_text("wedge\n" + "\n".join(f"{a} {b}" for a, b in points))
    np.testing.assert_allclose(read_coordinates(path), points)
