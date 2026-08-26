"""他のPCでリブ型紙生成を実行できるか確認する。"""

from importlib import import_module
from pathlib import Path
from typing import Any

import classes.Config as cf


REQUIRED_PACKAGES = (
    "ezdxf",
    "matplotlib",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "xlwings",
)


def collect_environment_status(workbook: Any) -> tuple[bool, str]:
    """必要なライブラリ・フォルダ・翼型データの状態を確認する。"""
    messages: list[str] = []
    ok = True

    for package in REQUIRED_PACKAGES:
        try:
            import_module(package)
        except ImportError:
            messages.append(f"× Pythonライブラリ不足: {package}")
            ok = False

    project_root = Path(__file__).resolve().parents[2]
    for relative_path in ("code", "Airfoil"):
        path = project_root / relative_path
        if not path.is_dir():
            messages.append(f"× フォルダ不足: {relative_path}")
            ok = False

    workbook_airfoil_dir = Path(workbook.fullname).parent / "Airfoil"
    if not workbook_airfoil_dir.is_dir():
        messages.append("× Excelと同じ階層に Airfoil フォルダがありません")
        ok = False

    output_dir = Path(cf.Settings.OUTPUTS_PATH)
    if not output_dir.is_dir():
        messages.append("× Outputs フォルダがありません")
        ok = False

    if ok:
        messages.append("○ リブ型紙生成の実行環境は準備できています。")
    else:
        messages.append("上記の × を解消してから再実行してください。")
    return ok, "\n".join(messages)
