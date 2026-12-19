"""Квадратуры: определения узлов и весов, точность, порядки сходимости."""

import numpy as np
import pytest

from feq.quadratures import gauss_legendre, make_quadrature, simpson, trapezoid


# ----------------------------------------------------------------------
# Трапеции
# ----------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 5, 17])
def test_trapezoid_nodes_weights(n):
    """Узлы равномерные, w0=wN=h/2, внутренние h, сумма весов = b-a."""
    q = trapezoid(n, 0.0, 2.0)
    h = 2.0 / n
    assert q.n_nodes == n + 1
    assert np.allclose(np.diff(q.nodes), h)
    assert np.isclose(q.weights[0], h / 2)
    assert np.isclose(q.weights[-1], h / 2)
    assert np.allclose(q.weights[1:-1], h)
    assert np.isclose(q.weights.sum(), 2.0)


def test_trapezoid_exact_for_linear():
    q = trapezoid(7, 0.0, 1.0)
    assert np.isclose(q.integrate(2 * q.nodes + 3), 4.0, atol=1e-14)


def test_trapezoid_second_order():
    exact = 1.0 - np.cos(1.0)          # int_0^1 sin t dt
    errs, hs = [], []
    for n in (10, 20, 40, 80):
        q = trapezoid(n)
        errs.append(abs(q.integrate(np.sin(q.nodes)) - exact))
    hs = [(1.0 / n) for n in (10, 20, 40, 80)]
    rates = [np.log(errs[i] / errs[i + 1]) / np.log(hs[i] / hs[i + 1])
             for i in range(len(errs) - 1)]
    assert all(1.9 < r < 2.1 for r in rates), rates


# ----------------------------------------------------------------------
# Симпсон
# ----------------------------------------------------------------------
def test_simpson_weights_pattern():
    q = simpson(4, 0.0, 1.0)
    h = 0.25
    assert np.allclose(q.weights, h / 3.0 * np.array([1, 4, 2, 4, 1]))


def test_simpson_exact_for_cubic():
    q = simpson(4, 0.0, 1.0)
    assert np.isclose(q.integrate(q.nodes ** 3), 0.25, atol=1e-14)


def test_simpson_fourth_order():
    exact = 0.5 * (np.e - 1.0)          # int_0^1 t e^t dt = 1 - ... используем e^x
    exact = np.e - 1.0                  # int_0^1 e^t dt
    errs = []
    for n in (4, 8, 16, 32):
        q = simpson(n)
        errs.append(abs(q.integrate(np.exp(q.nodes)) - exact))
    rates = [np.log(errs[i] / errs[i + 1]) / np.log(2.0) for i in range(len(errs) - 1)]
    assert all(r > 3.9 for r in rates), rates


def test_simpson_rejects_odd():
    with pytest.raises(ValueError):
        simpson(3)


# ----------------------------------------------------------------------
# Гаусс--Лежандр
# ----------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 3, 4, 8, 16])
def test_gauss_weights_sum_and_symmetry(n):
    q = gauss_legendre(n, 0.0, 3.0)
    assert np.isclose(q.weights.sum(), 3.0)
    # симметрия узлов относительно середины отрезка
    assert np.allclose(q.nodes + q.nodes[::-1], 3.0)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_gauss_exact_for_polynomials_degree_2n_1(n):
    """Квадратура Гаусса с n узлами точна для полиномов степени 2n-1."""
    q = gauss_legendre(n, -1.0, 1.0)
    for deg in range(2 * n):
        exact = 0.0 if deg % 2 else 2.0 / (deg + 1)
        assert np.isclose(q.integrate(q.nodes ** deg), exact, atol=1e-13), (n, deg)


def test_gauss_spectral_convergence():
    exact = np.e - 1.0
    errs = []
    for n in (2, 3, 4, 5, 6):
        q = gauss_legendre(n)
        errs.append(abs(q.integrate(np.exp(q.nodes)) - exact))
    assert errs[-1] < 1e-9
    assert errs[0] > errs[1] > errs[2] > errs[3]


def test_gauss_nodes_are_legendre_roots():
    n = 6
    q = gauss_legendre(n, -1.0, 1.0)
    P = np.polynomial.legendre.Legendre.basis(n)
    assert np.allclose(P(q.nodes), 0.0, atol=1e-13)


# ----------------------------------------------------------------------
def test_make_quadrature_node_count():
    for kind in ("trapezoid", "gauss"):
        assert make_quadrature(kind, 17).n_nodes == 17


def test_make_quadrature_unknown():
    with pytest.raises(ValueError):
        make_quadrature("monte-carlo", 10)
