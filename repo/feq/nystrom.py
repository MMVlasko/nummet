"""Дискретная система метода Нистрёма для обоих классов уравнений.

Квадратура с узлами :math:`t_j` и весами :math:`w_j` переводит
интегральное уравнение в систему

.. math:: \\Phi(U)_i = f(x_i) + \\lambda\\sum_j w_j\\, \\mathcal K(x_i,t_j,U_j),
          \\qquad F(U) = U - \\Phi(U) = 0,

где :math:`\\mathcal K` --- подынтегральное выражение:

* Гаммерштейн: :math:`\\mathcal K = K(x,t)\\,g(t,u)`;
* Урысон:      :math:`\\mathcal K = K(x,t,u)`.

Якобиан получается дифференцированием по :math:`U_k`:

.. math:: J_{ik} = \\delta_{ik} - \\lambda\\, w_k\\,
          \\frac{\\partial \\mathcal K}{\\partial u}(x_i,t_k,U_k)
          = \\delta_{ik} - \\lambda\\, A_{ik}(U),

где :math:`A_{ik}(U)=w_k\\,\\partial_u\\mathcal K(x_i,t_k,U_k)`. Для
Гаммерштейна :math:`A = W\\operatorname{diag}(\\partial_u g)` с
:math:`W_{ij}=w_jK(x_i,t_j)`; для Урысона матрица :math:`A` не имеет
диагональной структуры, так как :math:`\\partial_u K` зависит и от
:math:`x_i`, и от :math:`t_k`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equations import BaseProblem
from .quadratures import Quadrature


@dataclass
class NystromSystem:
    """Дискретная задача ``F(U) = U - Phi(U) = 0`` на сетке квадратуры.

    Attributes
    ----------
    problem, quad : BaseProblem, Quadrature
    F : ndarray, shape (n,)
        Значения свободного члена в узлах.
    """

    problem: BaseProblem
    quad: Quadrature
    F: np.ndarray

    # ------------------------------------------------------------------
    @classmethod
    def build(cls, problem: BaseProblem, quad: Quadrature) -> "NystromSystem":
        x = quad.nodes
        if x[0] < problem.a - 1e-14 or x[-1] > problem.b + 1e-14:
            raise ValueError("узлы квадратуры выходят за отрезок [a, b]")
        F = np.asarray(problem.f(x), dtype=float)
        if F.shape != x.shape:
            F = np.broadcast_to(F, x.shape).copy()
        return cls(problem=problem, quad=quad, F=F)

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return int(self.quad.nodes.size)

    @property
    def nodes(self) -> np.ndarray:
        return self.quad.nodes

    @property
    def weights(self) -> np.ndarray:
        return self.quad.weights

    @property
    def lam(self) -> float:
        return self.problem.lam

    def _grid(self):
        x = self.quad.nodes
        return x[:, None], x[None, :]

    # ------------------------------------------------------------------
    def A(self, U: np.ndarray) -> np.ndarray:
        """Матрица :math:`w_j\\,\\mathcal K(x_i,t_j,U_j)`."""
        X, T = self._grid()
        return self.quad.weights[None, :] * self.problem.integrand(X, T, np.asarray(U, float))

    def A_u(self, U: np.ndarray) -> np.ndarray:
        """Матрица :math:`w_j\\,\\partial_u\\mathcal K(x_i,t_j,U_j)`."""
        X, T = self._grid()
        return self.quad.weights[None, :] * self.problem.integrand_u(X, T, np.asarray(U, float))

    def phi(self, U: np.ndarray) -> np.ndarray:
        """Правая часть дискретной системы :math:`\\Phi(U)`."""
        return self.F + self.lam * self.A(U).sum(axis=1)

    def residual(self, U: np.ndarray) -> np.ndarray:
        """Невязка :math:`F(U) = U - \\Phi(U)`."""
        U = np.asarray(U, dtype=float)
        return U - self.phi(U)

    def residual_inf(self, U: np.ndarray) -> float:
        return float(np.linalg.norm(self.residual(U), np.inf))

    def jacobian(self, U: np.ndarray) -> np.ndarray:
        """Аналитический якобиан :math:`J = I - \\lambda A_u(U)`."""
        return np.eye(self.n) - self.lam * self.A_u(U)

    def iteration_matrix(self, U: np.ndarray) -> np.ndarray:
        """Матрица итерации Пикара :math:`\\lambda A_u(U)`."""
        return self.lam * self.A_u(U)

    def spectral_radius(self, U: np.ndarray) -> float:
        """Спектральный радиус матрицы итерации Пикара в точке ``U``."""
        return float(np.max(np.abs(np.linalg.eigvals(self.iteration_matrix(U)))))

    def cond_jacobian(self, U: np.ndarray) -> float:
        return float(np.linalg.cond(self.jacobian(U)))

    # ------------------------------------------------------------------
    def interpolant(self, U: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Нистрёмовский интерполянт в точках ``x``."""
        x = np.asarray(x, dtype=float)
        X = x.reshape(-1, 1)
        T = self.quad.nodes[None, :]
        integ = self.problem.integrand(X, T, np.asarray(U, float))
        return np.asarray(self.problem.f(x), dtype=float) + self.lam * (
            self.quad.weights[None, :] * integ
        ).sum(axis=1)

    def exact_at_nodes(self):
        u = self.problem.values_exact(self.quad.nodes)
        return None if u is None else np.asarray(u, dtype=float)

    def error_inf(self, U: np.ndarray) -> float:
        u = self.exact_at_nodes()
        if u is None:
            raise ValueError("у задачи нет точного решения")
        return float(np.max(np.abs(np.asarray(U, float) - u)))

    def __repr__(self) -> str:  # pragma: no cover
        return (f"NystromSystem({self.problem.name}, {self.quad.name}, "
                f"lam={self.lam}, N={self.n})")
