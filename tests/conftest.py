import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "tests"))


@pytest.fixture(scope="session")
def reference_book():
    """移植元のブック。設計データなのでリポジトリには入れず、環境変数で場所を渡す。"""
    path = os.environ.get("QX_REFERENCE_XLSM")
    if not path:
        pytest.skip("環境変数 QX_REFERENCE_XLSM に移植元ブックのパスを設定してください")
    from aircraft.excel_io import Workbook

    return Workbook(path)
