"""Уравнения Гаммерштейна и Урысона второго рода и тестовые задачи.

Гаммерштейн:
    u(x) = f(x) + lam * int_a^b K(x,t) g(t,u(t)) dt
Урысон:
    u(x) = f(x) + lam * int_a^b K(x,t,u(t)) dt

Оба класса приводятся к единому виду через **подынтегральное выражение**
``integrand(X, T, U)`` и его производную по значениям решения
``integrand_u(X, T, U)``:

* Гаммерштейн: ``integrand = K(X,T) * g(T,U)``,  ``integrand_u = K(X,T) * dg(T,U)``;
* Урысон:      ``integrand = K(X,T,U)``,         ``integrand_u = K_u(X,T,U)``.

Такая унификация позволяет реализовать дискретную систему, невязку и
якобиан один раз (см. :mod:`feq.nystrom`), а различия классов сосредоточить
в двух функциях задачи.

Везде ``X`` имеет форму ``(n,1)``, ``T`` --- ``(1,m)``, ``U`` --- ``(m,)``,
результат --- матрица ``(n,m)``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

Array = np.ndarray


# ======================================================================
# Базовый класс
# ======================================================================
@dataclass
class BaseProblem:
    """Общая часть описания задачи.

    Attributes
    ----------
    name, title : str
        Короткое имя (``"Test 1"``) и расшифровка для таблиц.
    a, b, lam : float
        Отрезок и параметр :math:`\\lambda`.
    f : callable
        Свободный член.
    exact : callable or None
        Точное решение (``None`` для теста 5).
    rho_unit : float
        Спектральный радиус матрицы итерации Пикара при :math:`\\lambda=1`
        на ветви точного решения, то есть
        :math:`\\rho(\\lambda)=|\\lambda|\\,\\rho_{\\text{unit}}`.
    lip_constant : callable
        Константа Липшица нелинейности по ``u`` (для Гаммерштейна --- ``L``,
        для Урысона --- ``L_K``) как функция приближённого решения.
    kernel_sup_norm : float
        :math:`\\sup|K|` (для Гаммерштейна входит в условие сжатия).
    factory : callable or None
        Фабрика ``lam -> Problem``: нужна, чтобы пересчитать ``f`` при
        продолжении по параметру.
    """

    name: str
    title: str
    a: float
    b: float
    lam: float
    f: Callable[[Array], Array]
    exact: Optional[Callable[[Array], Array]]
    rho_unit: float
    lip_constant: Callable[[Array], float]
    kernel_sup_norm: float
    factory: Optional[Callable[[float], "BaseProblem"]] = None
    notes: str = ""
    kind: str = "base"

    # ------------------------------------------------------------------
    @property
    def length(self) -> float:
        return self.b - self.a

    def with_lambda(self, lam: float) -> "BaseProblem":
        """Копия задачи с другим :math:`\\lambda` (f пересчитывается фабрикой)."""
        if self.factory is not None:
            return self.factory(float(lam))
        new = copy.copy(self)
        new.lam = float(lam)
        return new

    def values_exact(self, x: Array) -> Optional[Array]:
        return None if self.exact is None else np.asarray(self.exact(x), dtype=float)

    # ------------------------------------------------------------------
    def rho_analytic(self, lam: float) -> float:
        """Аналитический спектральный радиус на ветви точного решения."""
        return abs(float(lam)) * self.rho_unit

    def lambda_sufficient(self, U: Optional[Array] = None) -> float:
        """Граница :math:`|\\lambda|` из достаточного условия сжатия."""
        raise NotImplementedError

    # ------------------------------------------------------------------
    def integrand(self, X: Array, T: Array, U: Array) -> Array:
        raise NotImplementedError

    def integrand_u(self, X: Array, T: Array, U: Array) -> Array:
        raise NotImplementedError


# ======================================================================
# Уравнение Гаммерштейна
# ======================================================================
@dataclass
class HammersteinProblem(BaseProblem):
    """``u = f + lam * int K(x,t) g(t,u(t)) dt``."""

    kernel: Optional[Callable[[Array, Array], Array]] = None
    g: Optional[Callable[[Array, Array], Array]] = None
    dg: Optional[Callable[[Array, Array], Array]] = None
    kind: str = "hammerstein"

    def integrand(self, X, T, U):
        return self.kernel(X, T) * self.g(T, U[None, :])

    def integrand_u(self, X, T, U):
        return self.kernel(X, T) * self.dg(T, U[None, :])

    def lambda_sufficient(self, U=None):
        """::math:`|\\lambda| L M (b-a) < 1`  =>  :math:`|\\lambda| < 1/(L M (b-a))`."""
        L = self.lip_constant(np.zeros(1) if U is None else U)
        return 1.0 / (L * self.kernel_sup_norm * self.length)


# ======================================================================
# Уравнение Урысона
# ======================================================================
@dataclass
class UrysohnProblem(BaseProblem):
    """``u = f + lam * int K(x,t,u(t)) dt``."""

    kernel: Optional[Callable[[Array, Array, Array], Array]] = None
    kernel_u: Optional[Callable[[Array, Array, Array], Array]] = None
    kind: str = "urysohn"

    def integrand(self, X, T, U):
        return self.kernel(X, T, U[None, :])

    def integrand_u(self, X, T, U):
        return self.kernel_u(X, T, U[None, :])

    def lambda_sufficient(self, U=None):
        """::math:`|\\lambda| L_K (b-a) < 1`."""
        LK = self.lip_constant(np.zeros(1) if U is None else U)
        return 1.0 / (LK * self.length)


# ======================================================================
# Произвольная задача из заданных функций
# ======================================================================
def _fd_dg(dfun, eps: float = 1e-6):
    """Производная нелинейности по ``u``: ``dfun(T, U)``."""
    def deriv(T, U):
        return (dfun(T, U + eps) - dfun(T, U - eps)) / (2.0 * eps)
    return deriv


def _fd_dK(dfun, eps: float = 1e-6):
    """Производная ядра Урысона по ``u``: ``dfun(X, T, U)``."""
    def deriv(X, T, U):
        return (dfun(X, T, U + eps) - dfun(X, T, U - eps)) / (2.0 * eps)
    return deriv


def custom_problem(
    kind: str,
    a: float,
    b: float,
    lam: float,
    f: Callable[[Array], Array],
    K,
    g=None,
    dg=None,
    K_u=None,
    exact=None,
    name: str = "custom",
    eps_fd: float = 1e-6,
) -> BaseProblem:
    r"""Построить задачу по явно заданным функциям (для своих уравнений).

    Parameters
    ----------
    kind : {"hammerstein", "urysohn"}
    a, b, lam : float
        Отрезок и параметр.
    f : callable
        Свободный член, векторизованный по массиву точек.
    K : callable
        Гаммерштейн: ``K(X, T)``; Урысон: ``K(X, T, U)``.
    g, dg : callable, optional
        Нелинейность и её производная по ``u`` (только для Гаммерштейна).
        Если ``dg`` не задана, используется центральная разность.
    K_u : callable, optional
        Производная ядра по ``u`` (только для Урысона); по умолчанию —
        центральная разность.
    exact : callable, optional
        Точное решение, если известно.
    eps_fd : float
        Шаг конечных разностей для недостающих производных.

    Notes
    -----
    Аналитических значений :math:`\rho_{\text{unit}}` и константы Липшица
    для произвольной задачи нет, поэтому ``rho_analytic`` возвращает ``nan``
    (спектральный радиус считается численно: ``system.spectral_radius(U)``),
    а константа Липшица оценивается как
    :math:`\max_j|\partial_u\mathcal K(t_j,U_j)|` по текущему приближению.
    Это делает условие сжатия оценочным, а не гарантированным.
    """
    kind = str(kind).lower()
    lam = float(lam)
    common = dict(name=name, title=name, a=float(a), b=float(b), lam=lam,
                  f=f, exact=exact, rho_unit=float("nan"),
                  kernel_sup_norm=float("nan"), notes="задача пользователя")

    if kind in ("hammerstein", "г"):
        if g is None:
            raise ValueError("для уравнения Гаммерштейна нужна функция g(t,u)")
        if dg is None:
            dg = _fd_dg(g, eps_fd)

        def lip(U):
            return float(np.max(np.abs(dg(np.zeros_like(U), np.asarray(U, float)))))

        prob = HammersteinProblem(kernel=K, g=g, dg=dg, lip_constant=lip,
                                  **common)
    elif kind in ("urysohn", "у"):
        if K_u is None:
            K_u = _fd_dK(K, eps_fd)

        def lip(U):
            x = np.linspace(a, b, max(2, np.size(U)))
            X, T = x[:, None], x[None, :]
            return float(np.max(np.abs(K_u(X, T, np.asarray(U, float)))))

        prob = UrysohnProblem(kernel=K, kernel_u=K_u, lip_constant=lip, **common)
    else:
        raise ValueError(f"неизвестный тип уравнения: {kind!r}")

    prob.factory = lambda l: custom_problem(
        kind, a, b, l, f, K, g=g, dg=dg, K_u=K_u, exact=exact,
        name=name, eps_fd=eps_fd)
    return prob


# ======================================================================
# Тесты 1--4: Гаммерштейн (K=xt, g=t*u^2) и Урысон (K=xt*u^2+x^2*t*u)
# ======================================================================
E2 = np.e ** 2

# int_0^1 t^2 e^{2t} dt = (e^2-1)/4   -> тест 2
C2 = 0.25 * (E2 - 1.0)
# int_0^1 t e^{2t} dt = (e^2+1)/4     -> тест 4, первое слагаемое
C4A = 0.25 * (E2 + 1.0)
# int_0^1 t e^t dt = 1                -> тест 4, второе слагаемое
C4B = 1.0


def _xt(X, T):
    return X * T


def _g_hammer(T, U):
    """g(t,u) = t * u^2."""
    return T * U * U


def _dg_hammer(T, U):
    """d/du g(t,u) = 2 t u."""
    return 2.0 * T * U


def _ury_kernel(X, T, U):
    """K(x,t,u) = x t u^2 + x^2 t u."""
    return X * T * U * U + X * X * T * U


def _ury_kernel_u(X, T, U):
    """d/du K(x,t,u) = 2 x t u + x^2 t."""
    return 2.0 * X * T * U + X * X * T


# ----------------------------------------------------------------------
# Тест 1: Гаммерштейн, u = x
# ----------------------------------------------------------------------
def _test1(lam: float) -> HammersteinProblem:
    # int_0^1 x t * t * t^2 dt = x * int t^4 = x/5
    def f(x):
        return np.asarray(x, dtype=float) * (1.0 - lam / 5.0)

    prob = HammersteinProblem(
        name="Test 1",
        title=r"Гаммерштейн: $u=x$, $g=tu^2$, $K=xt$",
        a=0.0, b=1.0, lam=float(lam),
        f=f,
        exact=lambda x: np.asarray(x, dtype=float),
        # rho(lam) = lam * int_0^1 2 t^3 * t dt = 2 lam / 5
        rho_unit=2.0 / 5.0,
        # |d_u g| = 2|u|t <= 2 max|u|; на [0,1] заведомо |u|<=1
        lip_constant=lambda U: 2.0 * max(1.0, float(np.max(np.abs(U)))),
        kernel_sup_norm=1.0,
        kernel=_xt, g=_g_hammer, dg=_dg_hammer,
        notes=r"$\rho(\lambda)=2\lambda/5$, граница $|\lambda|<2{,}5$",
    )
    prob.factory = _test1
    return prob


def test1(lam: float = 0.5) -> HammersteinProblem:
    """Тест 1: Гаммерштейн, :math:`u=x`, :math:`g(t,u)=tu^2`, :math:`K=xt`."""
    return _test1(lam)


# ----------------------------------------------------------------------
# Тест 2: Гаммерштейн, u = e^x
# ----------------------------------------------------------------------
def _test2(lam: float) -> HammersteinProblem:
    # f(x) = e^x - lam * x * int_0^1 t^2 e^{2t} dt,  интеграл = (e^2-1)/4
    def f(x):
        x = np.asarray(x, dtype=float)
        return np.exp(x) - lam * x * C2

    prob = HammersteinProblem(
        name="Test 2",
        title=r"Гаммерштейн: $u=e^x$, $g=tu^2$, $K=xt$",
        a=0.0, b=1.0, lam=float(lam),
        f=f,
        exact=lambda x: np.exp(np.asarray(x, dtype=float)),
        # rho(lam) = lam * 2 * int_0^1 t^3 e^t dt = lam * (12 - 4e)
        rho_unit=12.0 - 4.0 * np.e,
        lip_constant=lambda U: 2.0 * max(float(np.e), float(np.max(np.abs(U)))),
        kernel_sup_norm=1.0,
        kernel=_xt, g=_g_hammer, dg=_dg_hammer,
        notes=r"$\rho(\lambda)=(12-4e)\lambda\approx1{,}127\lambda$",
    )
    prob.factory = _test2
    return prob


def test2(lam: float = 0.5) -> HammersteinProblem:
    """Тест 2: Гаммерштейн, :math:`u=e^x`."""
    return _test2(lam)


# ----------------------------------------------------------------------
# Тест 3: Урысон, u = x
# ----------------------------------------------------------------------
def _test3(lam: float) -> UrysohnProblem:
    # int (x t^3 + x^2 t^2) dt = x/4 + x^2/3
    def f(x):
        x = np.asarray(x, dtype=float)
        return x - lam * (x / 4.0 + x * x / 3.0)

    # матрица линеаризации на u=x в базисе (x, x^2): [[1/2, 2/5], [1/3, 1/4]]
    M = np.array([[0.5, 0.4], [1.0 / 3.0, 0.25]])
    rho_unit = float(np.max(np.abs(np.linalg.eigvals(M))))

    prob = UrysohnProblem(
        name="Test 3",
        title=r"Урысон: $u=x$, $K=xtu^2+x^2tu$",
        a=0.0, b=1.0, lam=float(lam),
        f=f,
        exact=lambda x: np.asarray(x, dtype=float),
        rho_unit=rho_unit,
        # sup |d_u K| = sup |2xtu + x^2 t| <= 2R + 1, на [0,1] заведомо R<=1
        lip_constant=lambda U: 2.0 * max(1.0, float(np.max(np.abs(U)))) + 1.0,
        kernel_sup_norm=2.0,
        kernel=_ury_kernel, kernel_u=_ury_kernel_u,
        notes=rf"$\rho(\lambda)={rho_unit:.4f}\lambda$",
    )
    prob.factory = _test3
    return prob


def test3(lam: float = 0.5) -> UrysohnProblem:
    """Тест 3: Урысон, :math:`u=x`."""
    return _test3(lam)


# ----------------------------------------------------------------------
# Тест 4: Урысон, u = e^x
# ----------------------------------------------------------------------
def _test4(lam: float) -> UrysohnProblem:
    # int t e^{2t} = (e^2+1)/4, int t e^t = 1
    def f(x):
        x = np.asarray(x, dtype=float)
        return np.exp(x) - lam * (x * C4A + x * x * C4B)

    # линеаризация на u=e^x: [[2(e-2), 2(6-2e)], [1/3, 1/4]]
    M = np.array([[2.0 * (np.e - 2.0), 2.0 * (6.0 - 2.0 * np.e)],
                  [1.0 / 3.0, 0.25]])
    rho_unit = float(np.max(np.abs(np.linalg.eigvals(M))))

    prob = UrysohnProblem(
        name="Test 4",
        title=r"Урысон: $u=e^x$, $K=xtu^2+x^2tu$",
        a=0.0, b=1.0, lam=float(lam),
        f=f,
        exact=lambda x: np.exp(np.asarray(x, dtype=float)),
        rho_unit=rho_unit,
        lip_constant=lambda U: 2.0 * max(float(np.e), float(np.max(np.abs(U)))) + 1.0,
        kernel_sup_norm=2.0 * float(np.e) + 1.0,
        kernel=_ury_kernel, kernel_u=_ury_kernel_u,
        notes=rf"$\rho(\lambda)={rho_unit:.4f}\lambda$",
    )
    prob.factory = _test4
    return prob


def test4(lam: float = 0.5) -> UrysohnProblem:
    """Тест 4: Урысон, :math:`u=e^x`."""
    return _test4(lam)


# ----------------------------------------------------------------------
# Тест 5: без точного решения (гауссово ядро)
# ----------------------------------------------------------------------
def _gauss_kernel(X, T):
    return np.exp(-((X - T) ** 2))


def _f5(x):
    """Гладкий свободный член для теста 5."""
    x = np.asarray(x, dtype=float)
    return 1.0 + 0.5 * np.cos(3.0 * np.pi * x)


def test5_hammerstein(lam: float = 0.5) -> HammersteinProblem:
    """Тест 5а: Гаммерштейн, :math:`K=e^{-(x-t)^2}`, :math:`g(t,u)=\\sin u+t`.

    Точного решения нет; сходимость проверяется правилом Рунге.
    Условие сжатия: :math:`L=1`, :math:`M=1`, то есть :math:`|\\lambda|<1`.
    """
    prob = HammersteinProblem(
        name="Test 5a",
        title=r"Гаммерштейн: $K=e^{-(x-t)^2}$, $g=\sin u+t$",
        a=0.0, b=1.0, lam=float(lam),
        f=_f5,
        exact=None,
        rho_unit=0.5,
        lip_constant=lambda U: 1.0,          # |cos u| <= 1
        kernel_sup_norm=1.0,
        kernel=_gauss_kernel,
        g=lambda T, U: np.sin(U) + T,
        dg=lambda T, U: np.cos(U),
        notes="нет точного решения; гладкое ядро, L=1",
    )
    prob.factory = test5_hammerstein
    return prob


def test5_urysohn(lam: float = 0.5) -> UrysohnProblem:
    """Тест 5б: Урысон, :math:`K(x,t,u)=e^{-(x-t)^2}\\sin u`.

    Условие сжатия: :math:`L_K=1`, то есть :math:`|\\lambda|<1`.
    """
    prob = UrysohnProblem(
        name="Test 5b",
        title=r"Урысон: $K=e^{-(x-t)^2}\sin u$",
        a=0.0, b=1.0, lam=float(lam),
        f=_f5,
        exact=None,
        rho_unit=0.5,
        lip_constant=lambda U: 1.0,          # |cos u| <= 1
        kernel_sup_norm=1.0,
        kernel=lambda X, T, U: _gauss_kernel(X, T) * np.sin(U),
        kernel_u=lambda X, T, U: _gauss_kernel(X, T) * np.cos(U),
        notes="нет точного решения; L_K=1",
    )
    prob.factory = test5_urysohn
    return prob


ALL_TESTS = {
    "test1": test1,
    "test2": test2,
    "test3": test3,
    "test4": test4,
    "test5a": test5_hammerstein,
    "test5b": test5_urysohn,
}


def make_problem(key: str, lam: float) -> BaseProblem:
    """Построить задачу по строковому ключу (``"test1"`` ... ``"test5b"``)."""
    try:
        return ALL_TESTS[key](lam)
    except KeyError:
        raise ValueError(f"неизвестная задача: {key!r}") from None
