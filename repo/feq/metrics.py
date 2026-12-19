"""Метрики погрешности и анализ сходимости."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .nystrom import NystromSystem


def max_error_vs_exact(system: NystromSystem, U: np.ndarray) -> float:
    """Погрешность в узлах :math:`\\max_i|U_i-u(x_i)|`."""
    return system.error_inf(U)


def observed_orders(sizes: Sequence[float], errors: Sequence[float]) -> list[float]:
    """Наблюдаемые порядки :math:`p_k=\\ln(e_k/e_{k+1})/\\ln(h_k/h_{k+1})`."""
    s = np.asarray(sizes, dtype=float)
    e = np.asarray(errors, dtype=float)
    out: list[float] = []
    for k in range(len(e) - 1):
        if e[k] <= 0 or e[k + 1] <= 0 or s[k] <= 0 or s[k + 1] <= 0:
            out.append(float("nan"))
            continue
        out.append(float(np.log(e[k] / e[k + 1]) / np.log(s[k] / s[k + 1])))
    return out


def compare_interpolants(system_coarse, U_coarse, system_fine, U_fine, npts: int = 401):
    """Сравнить два решения на общем наборе точек: ``(x, ||u_h-u_{h/2}||_inf)``."""
    a, b = system_coarse.problem.a, system_coarse.problem.b
    x = np.linspace(a, b, int(npts))
    u1 = system_coarse.interpolant(U_coarse, x)
    u2 = system_fine.interpolant(U_fine, x)
    return x, float(np.max(np.abs(u1 - u2)))


def runge_estimate(diff: float, p: float = 2.0) -> float:
    """Оценка Рунге :math:`e_h\\approx\\|u_h-u_{h/2}\\|/(2^p-1)`."""
    return float(diff / (2.0 ** p - 1.0))


def solve_and_measure(problem, quad, U: np.ndarray) -> dict:
    """Набор скалярных характеристик решения."""
    system = NystromSystem.build(problem, quad)
    out = {
        "n": system.n,
        "residual_inf": system.residual_inf(U),
        "cond_J": system.cond_jacobian(U),
        "spectral_radius": system.spectral_radius(U),
        "u_norm_inf": float(np.max(np.abs(U))),
    }
    if problem.exact is not None:
        out["error_inf"] = system.error_inf(U)
    return out
