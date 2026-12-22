"""リポジトリの主翼LLTで直した点の確認。ブックは同梱の QX-26.xlsm を使う。"""

import types

import LLT
import numpy as np
import pytest
from conftest import ROOT
from fake_excel import FakeBook
from LLT_function.calculate_aero import _polynomial_terms
from LLT_function.update_circulation import update_circulation


@pytest.fixture(scope="module")
def repository_book():
    return FakeBook(ROOT / "QX-26.xlsm")


def test_reynolds_number_uses_kinematic_viscosity(repository_book, monkeypatch):
    book = types.SimpleNamespace(caller=lambda: repository_book)
    monkeypatch.setattr(LLT, "xw", types.SimpleNamespace(Book=book))
    state = LLT.read_from_excel(Vair=10.0, alpha=0.0, hE=3.0)["State"]
    parameters = repository_book["パラメーター"]
    viscosity = parameters.range("D6").value
    assert state["mu"] == pytest.approx(viscosity / state["rho"])


def test_relaxation_starts_at_third_pass():
    wing = {"span_div": 1}
    old = np.zeros(2)
    # 1回目は循環がゼロ。2回目の値はそのまま使う
    update_circulation(wing, None, 1, np.zeros(2), old)
    gamma = np.array([1.0, 1.0])
    update_circulation(wing, None, 2, gamma, old)
    assert gamma == pytest.approx([1.0, 1.0])
    gamma[:] = 2.0
    update_circulation(wing, None, 3, gamma, old)
    assert gamma == pytest.approx([1.1, 1.1])


@pytest.mark.parametrize("n_terms", [15, 16])
def test_polynomial_derivative(n_terms):
    alpha, reynolds, h = 3.0, 4.0e5, 1e-5
    log_re = np.log10(reynolds)
    up, _ = _polynomial_terms(alpha + h, reynolds, log_re, n_terms)
    down, _ = _polynomial_terms(alpha - h, reynolds, log_re, n_terms)
    _, slope = _polynomial_terms(alpha, reynolds, log_re, n_terms)
    assert slope == pytest.approx((up - down) / (2.0 * h), rel=1e-6, abs=1e-6)
