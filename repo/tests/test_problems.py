"""Задачи: согласованность правой части с точным решением, аналитические оценки.

Проверяется главное свойство тестов 1--4: при подстановке точного решения
невязка дискретной системы равна только ошибке квадратуры, то есть при
достаточно точной квадратуре она близка к нулю.
"""

import numpy as np
import pytest

from feq import NystromSystem, gauss_legendre, make_problem
from feq import test1 as make_test1
from feq import test2 as make_test2
from feq import test3 as make_test3
from feq import test4 as make_test4
from feq import test5_hammerstein as make_test5a
from feq import test5_urysohn as make_test5b

G = gauss_legendre(120)      # практически точная квадратура
TESTS14 = [make_test1, make_test2, make_test3, make_test4]


# ----------------------------------------------------------------------
@pytest.mark.parametrize("maker", TESTS14)
@pytest.mark.parametrize("lam", [0.0, 0.1, 0.7, 1.5])
def test_exact_solution_satisfies_continuous_equation(maker, lam):
    """Невязка на точном решении при точной квадратуре ~ машинный нуль."""
    prob = maker(lam)
    system = NystromSystem.build(prob, G)
    U = prob.values_exact(system.nodes)
    assert system.residual_inf(U) < 1e-12


@pytest.mark.parametrize("maker", TESTS14)
def test_lambda_zero_f_is_exact(maker):
    """При lambda=0 правая часть совпадает с точным решением."""
    prob = maker(0.0)
    x = np.linspace(0, 1, 21)
    assert np.allclose(prob.f(x), prob.values_exact(x), atol=1e-14)


def test_test1_free_term():
    """f(x) = x(1 - lam/5)  для  int_0^1 x t^4 dt = x/5."""
    lam = 0.8
    prob = make_test1(lam)
    x = np.linspace(0, 1, 11)
    assert np.allclose(prob.f(x), x * (1.0 - lam / 5.0))


def test_test2_free_term():
    """f(x) = e^x - lam x (e^2-1)/4."""
    lam = 0.8
    prob = make_test2(lam)
    x = np.linspace(0, 1, 11)
    c = (np.e ** 2 - 1.0) / 4.0
    assert np.allclose(prob.f(x), np.exp(x) - lam * x * c)


def test_test3_free_term():
    """f(x) = x - lam (x/4 + x^2/3)."""
    lam = 0.8
    prob = make_test3(lam)
    x = np.linspace(0, 1, 11)
    assert np.allclose(prob.f(x), x - lam * (x / 4.0 + x * x / 3.0))


def test_test4_free_term():
    """f(x) = e^x - lam (x(e^2+1)/4 + x^2)."""
    lam = 0.8
    prob = make_test4(lam)
    x = np.linspace(0, 1, 11)
    c1 = (np.e ** 2 + 1.0) / 4.0
    assert np.allclose(prob.f(x), np.exp(x) - lam * (x * c1 + x * x))


# ----------------------------------------------------------------------
def test_rho_unit_values():
    """Аналитические спектральные радиусы на единицу lambda."""
    assert np.isclose(make_test1(0).rho_unit, 0.4)                 # 2/5
    assert np.isclose(make_test2(0).rho_unit, 12.0 - 4.0 * np.e)   # ~1.1269
    assert np.isclose(make_test3(0).rho_unit, 0.760951, atol=1e-5)
    assert np.isclose(make_test4(0).rho_unit, 1.696281, atol=1e-5)


def test_lambda_sufficient_hammerstein():
    """|lam| L M (b-a) < 1."""
    for maker, expected in ((make_test1, 0.5), (make_test2, 1.0 / (2.0 * np.e))):
        prob = maker(0.5)
        U = prob.values_exact(G.nodes)
        assert np.isclose(prob.lambda_sufficient(U), expected, atol=1e-9)


def test_lambda_sufficient_urysohn():
    """|lam| L_K (b-a) < 1."""
    prob3 = make_test3(0.5)
    U3 = prob3.values_exact(G.nodes)
    assert np.isclose(prob3.lambda_sufficient(U3), 1.0 / 3.0, atol=1e-9)
    prob4 = make_test4(0.5)
    U4 = prob4.values_exact(G.nodes)
    assert np.isclose(prob4.lambda_sufficient(U4), 1.0 / (2.0 * np.e + 1.0), atol=1e-9)


def test_urysohn_kernel_derivative():
    """d_u (x t u^2 + x^2 t u) = 2 x t u + x^2 t."""
    X = np.array([[0.3], [0.8]])
    T = np.array([[0.2, 0.6, 0.9]])
    U = np.array([0.5, 1.5, -0.3])
    prob = make_test3(0.5)
    analytic = prob.integrand_u(X, T, U)
    eps = 1e-6
    fd = (prob.integrand(X, T, U + eps) - prob.integrand(X, T, U - eps)) / (2 * eps)
    assert np.allclose(analytic, fd, atol=1e-8)


def test_hammerstein_integrand_structure():
    """Интегранд Гаммерштейна факторизуется: K(x,t) * g(t,u)."""
    prob = make_test1(0.5)
    X = np.array([[0.4]])
    T = np.array([[0.1, 0.5]])
    U = np.array([1.2, 0.7])
    assert np.allclose(prob.integrand(X, T, U), X * T * T * U ** 2)


def test_test5_have_no_exact_solution():
    for prob in (make_test5a(0.5), make_test5b(0.5)):
        assert prob.exact is None
        x = np.linspace(0, 1, 5)
        assert np.all(np.isfinite(prob.f(x)))
        U = np.ones(5)
        assert np.all(np.isfinite(prob.integrand(x[:, None], x[None, :], U)))


def test_make_problem_keys():
    for key in ("test1", "test2", "test3", "test4", "test5a", "test5b"):
        prob = make_problem(key, 0.3)
        assert prob.lam == 0.3
    with pytest.raises(ValueError):
        make_problem("test99", 0.3)


def test_with_lambda_rebuilds_free_term():
    p = make_test2(0.5)
    q = p.with_lambda(1.5)
    assert q.lam == 1.5
    assert not np.isclose(q.f(np.array([1.0]))[0], p.f(np.array([1.0]))[0])


# ----------------------------------------------------------------------
# Задача, заданная пользователем через f, K, g
# ----------------------------------------------------------------------
def test_custom_hammerstein_matches_test1():
    """custom_problem воспроизводит тест 1 при тех же функциях."""
    from feq import custom_problem, newton, trapezoid, NystromSystem

    prob = custom_problem(
        "hammerstein", 0.0, 1.0, 0.5,
        f=lambda x: np.asarray(x, float) * (1.0 - 0.5 / 5.0),
        K=lambda X, T: X * T,
        g=lambda T, U: T * U * U,
        dg=lambda T, U: 2.0 * T * U,
    )
    system = NystromSystem.build(prob, trapezoid(31))
    res = newton(system, tol=1e-12, max_iter=20)
    assert res.converged
    x = system.nodes
    assert np.max(np.abs(res.U - x)) < 1e-3


def test_custom_urysohn_fd_derivative_matches_analytic():
    """Без аналитической K_u якобиан считается по конечным разностям."""
    from feq import NystromSystem, custom_problem, trapezoid

    def K(X, T, U):
        return X * T * U * U + X * X * T * U

    def K_u(X, T, U):
        return 2.0 * X * T * U + X * X * T

    def f(x):
        x = np.asarray(x, float)
        return x - 0.5 * (x / 4.0 + x * x / 3.0)

    exact_jac = custom_problem("urysohn", 0, 1, 0.5, f=f, K=K, K_u=K_u)
    fd_jac = custom_problem("urysohn", 0, 1, 0.5, f=f, K=K)
    quad = trapezoid(15)
    q1 = NystromSystem.build(exact_jac, quad)
    q2 = NystromSystem.build(fd_jac, quad)
    U = q1.F + 0.2 * q1.nodes
    assert np.allclose(q1.jacobian(U), q2.jacobian(U), atol=1e-8)


def test_custom_problem_unknown_kind():
    from feq import custom_problem

    with pytest.raises(ValueError):
        custom_problem("вольтерра", 0, 1, 0.5, f=lambda x: x,
                       K=lambda X, T: X * T)


def test_custom_problem_with_lambda_rebuilds():
    from feq import custom_problem

    prob = custom_problem(
        "hammerstein", 0.0, 1.0, 0.2,
        f=lambda x: np.asarray(x, float), K=lambda X, T: X * T,
        g=lambda T, U: T * U * U, dg=lambda T, U: 2.0 * T * U,
    )
    other = prob.with_lambda(1.3)
    assert other.lam == 1.3
    assert np.isclose(other.a, prob.a) and np.isclose(other.b, prob.b)
