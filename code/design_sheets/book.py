"""計算シートのひな形を1つのブック（xlsx）に作る。

色・罫線・書式は、リポジトリのブックにあるシートに合わせる。
オレンジが入力、青がマクロの計算結果。
"""

from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.properties import PageSetupProperties

from design_sheets.layout import Form, Grid
from design_sheets.pages import DRAWING, DRAWING_PARTS, PAGES

FONT = "游ゴシック"
HEADER_FILL = PatternFill("solid", start_color="E8E8E8")
INPUT_FILL = PatternFill("solid", start_color="FBE3D6")
OUTPUT_FILL = PatternFill("solid", start_color="CAEEFB")
LINE = Side(style="thin")
BORDER = Border(left=LINE, right=LINE, top=LINE, bottom=LINE)
NUMBER_FORMAT = r"0.000_ ;[Red]\-0.000\ "
# 桁の大きい値と小さい値がある表は、有効桁数で表示する
WIDE_FORMAT = "0.000E+00"
WIDE_UNITS = ("mm^4", "mm^3", "1/deg", "1/rad")
COUNT_FORMAT = "0"
COUNT_UNITS = ("枚", "個", "か所", "桁", "点おき", "1/区間")
COUNT_KEYS = (
    "chord_div",
    "chord_panels",
    "divisions",
    "number",
    "pieces_along",
    "pieces_around",
)
CHART_SIZE = (16.0, 8.5)  # [cm]


def _number_format(item):
    if item.unit in WIDE_UNITS:
        return WIDE_FORMAT
    if item.unit in COUNT_UNITS or item.key in COUNT_KEYS:
        return COUNT_FORMAT
    return NUMBER_FORMAT


def _put(
    sheet, row, column, value=None, fill=None, number_format=None, center=False, wrap=False
):
    cell = sheet.cell(row, column)
    cell.value = value
    cell.font = Font(name=FONT, size=11)
    cell.border = BORDER
    cell.alignment = Alignment(
        horizontal="center" if center else None, vertical="center", wrap_text=wrap
    )
    if fill:
        cell.fill = fill
    if number_format:
        cell.number_format = number_format


def _title(sheet, block):
    cell = sheet.cell(block.row, block.column, block.title)
    cell.font = Font(name=FONT, size=11, bold=True)


def _choices(sheet, item, first, last, column):
    if item.choices:
        rule = DataValidation("list", formula1=f'"{",".join(item.choices)}"')
        rule.allow_blank = True
        letter = get_column_letter(column)
        rule.add(f"{letter}{first}:{letter}{last}")
        sheet.add_data_validation(rule)


def _add_form(sheet, form, values):
    _title(sheet, form)
    for i, name in enumerate(("名", "記号", "値", "単位")):
        _put(sheet, form.row + 1, form.column + i, name, HEADER_FILL, center=True)
    fill = OUTPUT_FILL if form.output else INPUT_FILL
    for i, item in enumerate(form.items):
        row = form.first_row + i
        _put(sheet, row, form.column, item.label)
        _put(sheet, row, form.column + 1, item.symbol or "-", center=True)
        value = None if form.output else values.get(item.key, item.default)
        _put(sheet, row, form.column + 2, value, fill, _number_format(item))
        _put(sheet, row, form.column + 3, item.unit, center=True)
        _choices(sheet, item, row, row, form.column + 2)


def _add_grid(sheet, grid, rows):
    _title(sheet, grid)
    fill = OUTPUT_FILL if grid.output else INPUT_FILL
    for j, item in enumerate(grid.items):
        column = grid.column + j
        symbol = item.symbol if item.symbol not in ("", "-") else ""
        label = f"{item.label}\n{symbol}" if symbol else item.label
        _put(sheet, grid.row + 1, column, label, HEADER_FILL, center=True, wrap=True)
        _put(sheet, grid.row + 2, column, item.unit, HEADER_FILL, center=True)
        for i in range(grid.rows):
            value = None
            if i < len(rows):
                value = rows[i].get(item.key, item.default)
            _put(sheet, grid.first_row + i, column, value, fill, _number_format(item))
        _choices(sheet, item, grid.first_row, grid.last_row, column)


def _add_chart(sheet, page, chart):
    grid = page.block(chart.grid)
    columns = {item.key: grid.column + i for i, item in enumerate(grid.items)}
    items = {item.key: item for item in grid.items}
    picture = ScatterChart(style=2)
    picture.scatterStyle = "lineMarker"
    picture.title = chart.title
    picture.width, picture.height = CHART_SIZE

    def reference(key):
        column = columns[key]
        return Reference(
            sheet,
            min_col=column,
            max_col=column,
            min_row=grid.first_row,
            max_row=grid.last_row,
        )

    for key in chart.ys:
        series = Series(reference(key), reference(chart.x), title=items[key].label)
        series.marker.symbol = "circle"
        series.marker.size = 5
        series.smooth = False
        picture.series.append(series)
    for axis, item in (
        (picture.x_axis, items[chart.x]),
        (picture.y_axis, items[chart.ys[0]]),
    ):
        axis.title = f"{item.label} [{item.unit}]"
        axis.delete = False
        axis.tickLblPos = "low"
        axis.number_format = "General"
    if len(chart.ys) == 1:
        picture.legend = None
    else:
        picture.legend.position = "b"
    sheet.add_chart(picture, f"{get_column_letter(chart.column)}{chart.row}")


def _grid_width(item):
    if item.key == "folder":
        return 70.0
    return max(18.0 if item.text else 12.0, min(26.0, 2.3 * len(item.label)))


def _column_widths(sheet, page):
    """列の幅。同じ列に縦の表と横の表があるときは、広いほうに合わせる。"""
    widths = {1: 3.0}
    for block in page.blocks:
        if isinstance(block, Form):
            sizes = (30.0, 11.0, 14.0, 14.0)
        else:
            sizes = [_grid_width(item) for item in block.items]
        for i, size in enumerate(sizes):
            column = block.column + i
            widths[column] = max(widths.get(column, 0.0), size)
        widths.setdefault(block.column + len(sizes), 3.0)
    for column, width in widths.items():
        sheet.column_dimensions[get_column_letter(column)].width = width


def add_page(workbook, page, initial):
    """initial は {表の key: 値の辞書、または辞書の並び}。"""
    sheet = workbook.create_sheet(page.name)
    sheet.sheet_view.showGridLines = False
    title = sheet.cell(page.title_row, 2, page.title)
    title.font = Font(name=FONT, size=14, bold=True)
    for i, note in enumerate(page.notes):
        sheet.cell(page.title_row + 1 + i, 2, note).font = Font(name=FONT, size=10, color="595959")
    for row, heading, note in page.sections:
        sheet.cell(row, 2, heading).font = Font(name=FONT, size=14, bold=True)
        sheet.cell(row + 1, 2, note).font = Font(name=FONT, size=10, color="595959")
        sheet.row_dimensions[row].height = 30
    for block in page.blocks:
        if isinstance(block, Grid):
            _add_grid(sheet, block, initial.get(block.key, []))
            sheet.row_dimensions[block.row + 1].height = 38
        else:
            _add_form(sheet, block, initial.get(block.key, {}))
    for chart in page.charts:
        _add_chart(sheet, page, chart)
    _column_widths(sheet, page)
    sheet.row_dimensions[page.title_row].height = 30
    sheet.page_setup.orientation = "landscape"
    sheet.page_setup.paperSize = sheet.PAPERSIZE_A3
    sheet.page_setup.fitToHeight = 0  # 縦は必要なページ数だけ使う
    sheet.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
    return sheet


def make_workbook(initial=None):
    """すべての計算シートを入れたブックを作る。initial は {シート名: 初期値}。

    三面図の部品表は、initial になければひな形の行を入れる。
    """
    initial = {DRAWING.name: {"parts": list(DRAWING_PARTS)}, **(initial or {})}
    workbook = Workbook()
    workbook.remove(workbook.active)
    for page in PAGES:
        add_page(workbook, page, initial.get(page.name, {}))
    return workbook
