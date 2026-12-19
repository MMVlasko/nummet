"""Решатели дискретной системы Нистрёма.

* ``picard`` --- метод простых итераций (M1);
* ``newton`` --- метод Ньютона с аналитическим якобианом (M2);
* ``continuation`` --- продолжение по параметру :math:`\\lambda`.

Все решатели не зависят от класса уравнения: они работают с
:class:`feq.nystrom.NystromSystem`, а различия Гаммерштейна и Урысона
инкапсулированы в функциях ``integrand`` / ``integrand_u``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .equations import BaseProblem
from .nystrom import NystromSystem
from .quadratures import Quadrature


@dataclass
class SolveResult:
    """Результат работы численного метода.

    Attributes
    ----------
    U : ndarray
        Приближённое решение в узлах.
    method : str
        ``"picard"`` или ``"newton"``.
    iterations : int
        Число выполненных итераций.
    residual_inf : float
        :math:`\\|F(U)\\|_\\infty`.
    time_s : float
        Время работы.
    converged : bool
        Достигнут ли критерий остановки.
    history : list of float
        Нормы шага по итерациям.
    cond_J : float
        Число обусловленности якобиана в найденной точке.
    message : str
        Диагностика.
    """

    U: np.ndarray
    method: str
    iterations: int
    residual_inf: float
    time_s: float
    converged: bool
    history: List[float] = field(default_factory=list)
    cond_J: float = float("nan")
    message: str = ""

    @property
    def rate(self) -> float:
        """Эмпирический показатель сходимости по трём последним шагам."""
        e = np.asarray(self.history[-3:], dtype=float)
        e = e[e > 0]
        if e.size < 3:
            return float("nan")
        return float(np.log(e[-1] / e[-2]) / np.log(e[-2] / e[-3]))


def _initial_guess(system: NystromSystem, u0: Optional[np.ndarray]) -> np.ndarray:
    if u0 is None:
        return system.F.copy()
    u0 = np.asarray(u0, dtype=float)
    if u0.shape != system.F.shape:
        raise ValueError(f"начальное приближение формы {u0.shape}, ожидалась {system.F.shape}")
    return u0.copy()


# ----------------------------------------------------------------------
# M1: итерация Пикара
# ----------------------------------------------------------------------
def picard(
    system: NystromSystem,
    tol: float = 1e-10,
    max_iter: int = 1000,
    u0: Optional[np.ndarray] = None,
) -> SolveResult:
    """Метод простых итераций :math:`U^{(k+1)} = \\Phi(U^{(k)})`.

    Сходится локально с линейной скоростью, если спектральный радиус
    :math:`\\rho(\\lambda A_u(U^*))<1`. Критерий остановки:
    :math:`\\|U^{(k+1)}-U^{(k)}\\|_\\infty \\le \\varepsilon(1+\\|U^{(k+1)}\\|_\\infty)`.
    """
    U = _initial_guess(system, u0)
    history: List[float] = []
    t0 = time.perf_counter()
    converged, message, it = False, "", 0

    for it in range(1, int(max_iter) + 1):
        U_new = system.phi(U)
        if not np.all(np.isfinite(U_new)):
            message = "расходимость: переполнение"
            break
        step = float(np.linalg.norm(U_new - U, np.inf))
        history.append(step)
        U = U_new
        if step <= tol * (1.0 + float(np.linalg.norm(U, np.inf))):
            converged = True
            break
        if step > 1e12:
            message = "расходимость: норма шага превысила 1e12"
            break
    elapsed = time.perf_counter() - t0

    res = system.residual_inf(U) if np.all(np.isfinite(U)) else float("inf")
    cond = system.cond_jacobian(U) if np.all(np.isfinite(U)) else float("inf")
    return SolveResult(U=U, method="picard", iterations=it, residual_inf=res,
                       time_s=elapsed, converged=converged, history=history,
                       cond_J=cond, message=message)


# ----------------------------------------------------------------------
# M2: метод Ньютона
# ----------------------------------------------------------------------
def newton(
    system: NystromSystem,
    tol: float = 1e-10,
    max_iter: int = 50,
    u0: Optional[np.ndarray] = None,
    line_search: bool = False,
) -> SolveResult:
    """Метод Ньютона для :math:`F(U)=U-\\Phi(U)=0` с аналитическим якобианом."""
    U = _initial_guess(system, u0)
    history: List[float] = []
    t0 = time.perf_counter()
    converged, message, cond, it = False, "", float("nan"), 0

    r = system.residual(U)
    r_inf = float(np.linalg.norm(r, np.inf))
    if r_inf <= tol:
        converged, message = True, "начальное приближение уже является решением"

    for it in range(1, int(max_iter) + 1):
        if converged:
            break
        J = system.jacobian(U)
        cond = float(np.linalg.cond(J))
        if cond > 1e15 and not message:
            message = f"якобиан практически вырожден (cond={cond:.2e})"
        try:
            step = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError as exc:  # pragma: no cover
            message = f"сбой решения линейной системы: {exc}"
            break
        if not np.all(np.isfinite(step)):
            message = "расходимость: не конечный шаг"
            break

        if line_search:
            alpha, r_norm = 1.0, float(np.linalg.norm(r, np.inf))
            for _ in range(20):
                if np.linalg.norm(system.residual(U + alpha * step), np.inf) < r_norm:
                    break
                alpha *= 0.5
            step = alpha * step

        U = U + step
        r = system.residual(U)
        r_inf = float(np.linalg.norm(r, np.inf))
        history.append(float(np.linalg.norm(step, np.inf)))
        if r_inf <= tol:
            converged = True
            break
        if np.linalg.norm(step, np.inf) <= tol * (1.0 + float(np.linalg.norm(U, np.inf))):
            converged = r_inf <= 1e3 * tol
            message = message or "шаг ниже допуска, невязка не достигла tol"
            break

    return SolveResult(U=U, method="newton", iterations=it, residual_inf=r_inf,
                       time_s=time.perf_counter() - t0, converged=converged,
                       history=history, cond_J=cond, message=message)


# ----------------------------------------------------------------------
def solve(problem: BaseProblem, quad: Quadrature, method: str = "newton",
          tol: float = 1e-10, max_iter: Optional[int] = None,
          u0: Optional[np.ndarray] = None, line_search: bool = False):
    """Собрать систему и решить её выбранным методом."""
    system = NystromSystem.build(problem, quad)
    if method == "picard":
        res = picard(system, tol=tol, max_iter=max_iter or 2000, u0=u0)
    elif method == "newton":
        res = newton(system, tol=tol, max_iter=max_iter or 50, u0=u0,
                     line_search=line_search)
    else:
        raise ValueError(f"неизвестный метод: {method!r}")
    return system, res


def track_branch(
    problem: BaseProblem,
    quad: Quadrature,
    lam_target: float,
    lam_start: float = 0.05,
    step0: float = 0.05,
    min_step: float = 1.0 / 256.0,
    tol: float = 1e-11,
    max_iter: int = 60,
    u0: Optional[np.ndarray] = None,
) -> list[tuple[float, SolveResult]]:
    r"""Отследить ветвь решения адаптивным продолжением по параметру.

    В отличие от :func:`continuation` с равномерным шагом, здесь шаг по
    :math:`\lambda` дробится вдвое, если очередная задача не решается:
    последняя удачная точка сохраняется, и попытка повторяется с меньшим
    шагом. После успеха шаг снова растёт (не более чем в 1,5 раза). Это
    позволяет пройти сильно отталкивающую ветвь (большое :math:`\rho`),
    где равномерный шаг срывается на другое решение.

    Returns
    -------
    list of (lam, SolveResult)
        Пары «значение параметра — решение» вдоль ветви.
    """
    path: list[tuple[float, SolveResult]] = []
    step = float(step0)
    lam = float(lam_start)
    warm = u0
    guard = 0

    def solve_at(lam_value: float, guess):
        prob = problem.with_lambda(lam_value)
        system = NystromSystem.build(prob, quad)
        return newton(system, tol=tol, max_iter=max_iter, u0=guess)

    while lam <= lam_target + 1e-12 and guard < 10000:
        guard += 1
        res = solve_at(lam, warm)
        ok = res.converged and np.isfinite(res.residual_inf) and res.residual_inf <= 1e-6
        if ok:
            path.append((lam, res))
            warm = res.U
            if lam >= lam_target - 1e-12:
                break
            step = min(step * 1.5, step0 * 4.0)
            lam = min(lam + step, lam_target)
        else:
            step *= 0.5
            if step < min_step:
                break
            lam = (path[-1][0] if path else lam_start) + step
            lam = min(lam, lam_target)
    return path


def continuation(
    problem: BaseProblem,
    quad: Quadrature,
    lambdas: Sequence[float],
    method: str = "newton",
    tol: float = 1e-10,
    max_iter: int = 100,
    u0: Optional[np.ndarray] = None,
) -> list[SolveResult]:
    """Продолжение по параметру :math:`\\lambda` с тёплым стартом."""
    results: list[SolveResult] = []
    warm = u0
    for lam in lambdas:
        prob = problem.with_lambda(float(lam))
        system = NystromSystem.build(prob, quad)
        res = (picard(system, tol=tol, max_iter=max_iter, u0=warm)
               if method == "picard"
               else newton(system, tol=tol, max_iter=max_iter, u0=warm))
        results.append(res)
        warm = res.U
    return results
