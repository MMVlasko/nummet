"""Решатели M1 и M2 для обоих классов уравнений.

Покрываются: сходимость итерации Пикара на тестах 1--4, квадратичная
скорость метода Ньютона, совпадение аналитического якобиана с
конечно-разностным на случайных векторах (для Гаммерштейна и Урысона),
порядок сходимости по сетке, поведение за границей сжатия и продолжение
по параметру.
"""

import numpy as np
import pytest

from feq import (
    NystromSystem,
    gauss_legendre,
    make_problem,
    make_quadrature,
    newton,
    observed_orders,
    picard,
    simpson,
    trapezoid,
)
from feq import test1 as make_test1
from feq import test2 as make_test2
from feq import test3 as make_test3
from feq import test4 as make_test4
from feq import test5_hammerstein as make_test5a
from feq import test5_urysohn as make_test5b
from feq.solvers import track_branch

TESTS14 = [make_test1, make_test2, make_test3, make_test4]
N = 64


# ----------------------------------------------------------------------
# M1: итерация Пикара на тестах 1--4
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", TESTS14)
@pytest.mark.parametrize("lam", [0.1, 0.5])
def test_picard_converges_below_threshold(maker, lam):
    """Ниже порога rho<1 итерация Пикара сходится к точному решению."""
    prob = maker(lam)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    res = picard(system, tol=1e-10, max_iter=3000)
    assert res.converged
    assert res.residual_inf < 1e-9
    assert system.error_inf(res.U) < 1e-2
    assert res.iterations > 0


@pytest.mark.parametrize("maker", TESTS14)
def test_picard_fails_above_threshold(maker):
    """При rho>1.4 Пикар не сходится к целевой ветви."""
    lam = 1.6 / maker(0).rho_unit
    prob = maker(lam)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    res = picard(system, tol=1e-10, max_iter=400)
    if res.converged:
        assert system.error_inf(res.U) > 5e-2      # ушёл на другую ветвь
    else:
        assert not res.converged


def test_picard_iteration_count_matches_rho():
    """Число итераций согласуется с оценкой k >= ln(eps)/ln(rho)."""
    prob = make_test1(1.0)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    res = picard(system, tol=1e-10, max_iter=3000)
    rho = prob.rho_analytic(1.0)                   # 0.4
    estimate = np.log(1e-10) / np.log(rho)
    assert 0.4 * estimate <= res.iterations <= 1.6 * estimate + 5


# ----------------------------------------------------------------------
# M2: метод Ньютона
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", TESTS14)
@pytest.mark.parametrize("lam", [0.1, 0.5])
def test_newton_reaches_exact_solution(maker, lam):
    prob = maker(lam)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    res = newton(system, tol=1e-12, max_iter=50)
    assert res.converged
    assert res.residual_inf < 1e-11
    assert system.error_inf(res.U) < 1e-2
    assert res.iterations <= 8


@pytest.mark.parametrize("maker", TESTS14)
def test_newton_faster_than_picard(maker):
    prob = maker(0.8 / maker(0).rho_unit)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    assert (newton(system, tol=1e-10, max_iter=50).iterations
            < picard(system, tol=1e-10, max_iter=5000).iterations)


def test_newton_quadratic_convergence():
    """Отношение логарифмов норм последовательных шагов близко к 2."""
    prob = make_test3(0.5)
    system = NystromSystem.build(prob, trapezoid(N - 1))
    res = newton(system, tol=1e-14, max_iter=20)
    h = np.array([x for x in res.history if x > 0])
    assert h.size >= 3
    ratios = np.log(h[-3:-1]) / np.log(h[-4:-2])
    assert np.all(ratios > 1.5), (ratios, h)


# ----------------------------------------------------------------------
# Якобиан: аналитика против конечных разностей на СЛУЧАЙНЫХ векторах
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", [make_test1, make_test2, make_test3, make_test4,
                                   make_test5a, make_test5b])
def test_jacobian_matches_finite_differences_random(maker):
    rng = np.random.default_rng(11)
    prob = maker(0.7)
    system = NystromSystem.build(prob, trapezoid(15))
    U = system.F + 0.3 * rng.standard_normal(system.n)
    J = system.jacobian(U)
    eps = 1e-6
    Jfd = np.zeros_like(J)
    for j in range(system.n):
        e = np.zeros(system.n)
        e[j] = eps
        Jfd[:, j] = (system.residual(U + e) - system.residual(U - e)) / (2 * eps)
    assert np.allclose(J, Jfd, atol=1e-7), np.max(np.abs(J - Jfd))


def test_hammerstein_jacobian_is_diagonal_times_w():
    """J = I - lam W diag(g_u): J - I имеет ранг 1 при вырожденном ядре."""
    prob = make_test2(0.5)
    system = NystromSystem.build(prob, trapezoid(31))
    U = 1.0 + 0.2 * system.nodes
    J = system.jacobian(U)
    # K=xt -> A = lam W diag(g_u) должна иметь ранг 1
    A = np.eye(system.n) - J
    assert np.linalg.matrix_rank(A, tol=1e-10) == 1


def test_urysohn_jacobian_is_not_diagonal_structured():
    """Для Урысона A = lam w_k d_u K(x_i,t_k,U_k) не сводится к W*diag.

    d_u K = x*(2 t U_k) + x^2 * t: по x всего два слагаемых, поэтому
    A = x (.) b1 + x^2 (.) b2 имеет ранг 2, а не 1, как у Гаммерштейна,
    где A = w_j K(x_i,t_j) g_u(t_j,U_j) факторизуется в W diag(g_u).
    """
    prob = make_test4(0.5)
    system = NystromSystem.build(prob, trapezoid(31))
    U = 1.0 + 0.2 * system.nodes
    A = np.eye(system.n) - system.jacobian(U)
    sv = np.linalg.svd(A, compute_uv=False)
    assert np.sum(sv > 1e-8 * sv[0]) == 2, sv[:5]


def test_urysohn_jacobian_matches_explicit_formula():
    """J_ik = delta_ik - lam w_k d_u K(x_i,t_k,U_k)."""
    prob = make_test3(0.6)
    system = NystromSystem.build(prob, trapezoid(11))
    rng = np.random.default_rng(5)
    U = 1.0 + 0.1 * rng.standard_normal(system.n)
    x = system.nodes
    explicit = np.eye(system.n)
    for i in range(system.n):
        for k in range(system.n):
            duK = 2.0 * x[i] * x[k] * U[k] + x[i] ** 2 * x[k]
            explicit[i, k] -= prob.lam * system.weights[k] * duK
    assert np.allclose(system.jacobian(U), explicit, atol=1e-12)


def test_spectral_radius_matches_analytic_branch():
    """Численный rho на точном решении согласуется с аналитическим."""
    for maker in TESTS14:
        lam = 0.4
        prob = maker(lam)
        system = NystromSystem.build(prob, trapezoid(63))
        U = prob.values_exact(system.nodes)
        assert abs(system.spectral_radius(U) - prob.rho_analytic(lam)) < 2e-3


# ----------------------------------------------------------------------
# Сходимость по сетке
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", TESTS14)
def test_trapezoid_second_order_grid(maker):
    errs, hs = [], []
    for n_nodes in (9, 17, 33, 65):
        prob = maker(0.5)
        quad = trapezoid(n_nodes - 1)
        system = NystromSystem.build(prob, quad)
        res = newton(system, tol=1e-13, max_iter=30)
        errs.append(system.error_inf(res.U))
        hs.append(float(np.max(np.diff(quad.nodes))))
    rates = observed_orders(hs, errs)
    assert all(1.7 < r < 2.4 for r in rates), rates


def test_gauss_reaches_machine_precision():
    prob = make_test2(0.5)
    system = NystromSystem.build(prob, gauss_legendre(12))
    res = newton(system, tol=1e-14, max_iter=30)
    assert system.error_inf(res.U) < 1e-11


def test_simpson_fourth_order_grid():
    """Симпсон на гладком решении даёт порядок выше, чем трапеции."""
    errs, hs = [], []
    for n_nodes in (9, 17, 33):
        prob = make_test2(0.5)
        quad = make_quadrature("simpson", n_nodes)
        system = NystromSystem.build(prob, quad)
        res = newton(system, tol=1e-13, max_iter=30)
        errs.append(system.error_inf(res.U))
        hs.append(float(np.max(np.diff(quad.nodes))))
    rates = observed_orders(hs, errs)
    assert all(r > 3.0 for r in rates), rates


def test_error_decreases_with_refinement():
    prev = np.inf
    for n_nodes in (9, 17, 33, 65):
        prob = make_test3(0.5)
        system = NystromSystem.build(prob, trapezoid(n_nodes - 1))
        res = newton(system, tol=1e-13, max_iter=30)
        err = system.error_inf(res.U)
        assert err < prev
        prev = err


# ----------------------------------------------------------------------
# Тест 5: без точного решения
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", [make_test5a, make_test5b])
def test_test5_solves_and_converges(maker):
    prob = maker(0.5)
    system = NystromSystem.build(prob, trapezoid(31))
    res = newton(system, tol=1e-12, max_iter=50)
    assert res.converged
    assert res.residual_inf < 1e-11
    assert np.all(np.abs(res.U) < 10.0)


@pytest.mark.parametrize("maker", [make_test5a, make_test5b])
def test_test5_runge_second_order(maker):
    diffs, hs = [], []
    prev = None
    for n_nodes in (17, 33, 65):
        prob = maker(0.5)
        quad = trapezoid(n_nodes - 1)
        system = NystromSystem.build(prob, quad)
        res = newton(system, tol=1e-12, max_iter=50)
        if prev is not None:
            from feq.metrics import compare_interpolants
            _, d = compare_interpolants(prev[0], prev[1], system, res.U)
            diffs.append(d)
            hs.append(float(np.max(np.diff(quad.nodes))))
        prev = (system, res.U)
    rates = observed_orders(hs, diffs)
    assert all(1.8 < r < 2.3 for r in rates), rates


# ----------------------------------------------------------------------
# Продолжение по параметру и интерполянт
# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", TESTS14)
def test_continuation_reaches_target_branch(maker):
    """Адаптивное продолжение возвращает целевую ветвь при lam=1.5."""
    quad = trapezoid(N - 1)
    prob = maker(1.5)
    system = NystromSystem.build(prob, quad)
    path = track_branch(maker(0.05), quad, 1.5, tol=1e-11, max_iter=60)
    assert path, "продолжение не дошло до цели"
    assert abs(path[-1][0] - 1.5) < 1e-9
    assert system.error_inf(path[-1][1].U) < 1e-2


def test_interpolant_matches_nodes():
    prob = make_test4(0.4)
    system = NystromSystem.build(prob, trapezoid(31))
    res = newton(system, tol=1e-12, max_iter=30)
    assert np.allclose(system.interpolant(res.U, system.nodes), res.U, atol=1e-12)


def test_cond_jacobian_reported():
    prob = make_test1(0.5)
    system = NystromSystem.build(prob, trapezoid(31))
    res = newton(system, tol=1e-12, max_iter=20)
    assert np.isfinite(res.cond_J)
    assert res.cond_J > 1.0


def test_picard_other_initial_guess():
    prob = make_test3(0.5)
    system = NystromSystem.build(prob, trapezoid(31))
    res = picard(system, tol=1e-10, max_iter=3000, u0=2.0 * system.F)
    assert res.converged
    assert system.error_inf(res.U) < 1e-2
