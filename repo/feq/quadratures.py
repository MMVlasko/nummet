"""Квадратурные правила для метода Нистрёма.

Каждое правило возвращает :class:`Quadrature` с узлами ``nodes`` и весами
``weights`` такими, что

.. math:: \\int_a^b \\varphi(t)\\,dt \\approx \\sum_{j=0}^{N-1} w_j\\,\\varphi(t_j).

Соглашение о размерах (важно для отчёта):

* ``trapezoid(n)``   --- ``n`` интервалов, ``N = n+1`` узлов, ``h = (b-a)/n``;
* ``simpson(n)``     --- ``n`` интервалов (``n`` чётно), ``N = n+1`` узлов;
* ``gauss_legendre(N)`` --- ``N`` узлов, шаг ``h`` не определён, для графиков
  используется ``h = max_j (t_{j+1} - t_j)``.

Фабрика :func:`make_quadrature` принимает *число узлов* ``N``, чтобы разные
правила можно было сравнивать на сетках одинакового размера.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Quadrature:
    """Квадратурное правило на отрезке ``[a, b]``.

    Attributes
    ----------
    name : str
        Имя правила для таблиц и подписей.
    nodes : numpy.ndarray
        Узлы ``t_j``, возрастающая последовательность длины ``N``.
    weights : numpy.ndarray
        Веса ``w_j`` той же длины.
    order : str
        Асимптотический порядок погрешности (строка для отчёта).
    kind : str
        ``"newton_cotes"`` или ``"gauss"``.
    """

    name: str
    nodes: np.ndarray
    weights: np.ndarray
    order: str
    kind: str

    def __len__(self) -> int:
        return int(self.nodes.size)

    @property
    def n_nodes(self) -> int:
        return int(self.nodes.size)

    @property
    def h(self) -> float:
        """Эффективный шаг сетки: максимальное расстояние между соседними узлами."""
        return float(np.max(np.diff(self.nodes)))

    def integrate(self, values: np.ndarray) -> float:
        """Применить правило к массиву значений в узлах."""
        return float(np.dot(self.weights, values))

    def __repr__(self) -> str:  # pragma: no cover
        return f"Quadrature({self.name}, N={self.n_nodes})"


def _check_interval(a: float, b: float) -> None:
    if not (b > a):
        raise ValueError(f"требуется b > a, получено a={a}, b={b}")


# ----------------------------------------------------------------------
# 1. Составная формула трапеций
# ----------------------------------------------------------------------
def trapezoid(n: int, a: float = 0.0, b: float = 1.0) -> Quadrature:
    """Составная формула трапеций с ``n`` интервалами (``n+1`` узлов).

    Узлы равномерные: :math:`t_j = a + jh`, :math:`h=(b-a)/n`. Веса:
    :math:`w_0=w_n=h/2`, :math:`w_j=h` при :math:`0<j<n`.
    Погрешность на дважды непрерывно дифференцируемой функции:
    :math:`-(b-a)h^2\\varphi''(\\xi)/12`, то есть :math:`O(h^2)`.
    """
    _check_interval(a, b)
    n = int(n)
    if n < 1:
        raise ValueError("число интервалов должно быть >= 1")
    h = (b - a) / n
    nodes = a + h * np.arange(n + 1, dtype=float)
    weights = np.full(n + 1, h, dtype=float)
    weights[0] = weights[-1] = 0.5 * h
    return Quadrature(f"trap(N={n + 1})", nodes, weights, "O(h^2)", "newton_cotes")


# ----------------------------------------------------------------------
# 2. Составная формула Симпсона
# ----------------------------------------------------------------------
def simpson(n: int, a: float = 0.0, b: float = 1.0) -> Quadrature:
    """Составная формула Симпсона; ``n`` --- чётное число интервалов.

    Узлы равномерные, :math:`t_j=a+jh`, :math:`h=(b-a)/n`. Веса:
    :math:`w_j=\\tfrac{h}{3}\\cdot\\{1,4,2,4,\\dots,4,1\\}` (4 на нечётных
    индексах, 2 на чётных внутренних). Погрешность
    :math:`-(b-a)h^4\\varphi^{(4)}(\\xi)/180`, то есть :math:`O(h^4)`.
    """
    _check_interval(a, b)
    n = int(n)
    if n < 2 or n % 2 != 0:
        raise ValueError("для Симпсона число интервалов должно быть чётным и >= 2")
    h = (b - a) / n
    nodes = a + h * np.arange(n + 1, dtype=float)
    weights = np.ones(n + 1, dtype=float)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    weights *= h / 3.0
    return Quadrature(f"simp(N={n + 1})", nodes, weights, "O(h^4)", "newton_cotes")


# ----------------------------------------------------------------------
# 3. Квадратура Гаусса--Лежандра
# ----------------------------------------------------------------------
def gauss_legendre(n: int, a: float = 0.0, b: float = 1.0) -> Quadrature:
    """Квадратура Гаусса--Лежандра с ``n`` узлами.

    Узлы --- корни полинома Лежандра :math:`P_n` на :math:`[-1,1]`,
    переведённые на :math:`[a,b]`:
    :math:`t_j = \\tfrac{a+b}{2} + \\tfrac{b-a}{2}\\xi_j`. Веса
    :math:`w_j = \\tfrac{b-a}{2}\\cdot\\tfrac{2}{(1-\\xi_j^2)\\,[P_n'(\\xi_j)]^2}`.
    Правило точно для полиномов степени :math:`2n-1`; для аналитических
    подынтегральных функций погрешность убывает экспоненциально по ``n``.
    """
    _check_interval(a, b)
    n = int(n)
    if n < 1:
        raise ValueError("число узлов должно быть >= 1")
    xi, w = np.polynomial.legendre.leggauss(n)
    nodes = 0.5 * (b - a) * xi + 0.5 * (a + b)
    weights = 0.5 * (b - a) * w
    idx = np.argsort(nodes)
    return Quadrature(
        f"gauss(N={n})", nodes[idx], weights[idx], "экспоненциальная", "gauss"
    )


# ----------------------------------------------------------------------
def make_quadrature(kind: str, n_nodes: int, a: float = 0.0, b: float = 1.0) -> Quadrature:
    """Построить квадратуру по имени, задавая **число узлов** ``N``.

    Parameters
    ----------
    kind : {"trapezoid", "simpson", "gauss"}
    n_nodes : int
        Требуемое число узлов ``N``.
    """
    kind = kind.lower()
    n = int(n_nodes)
    if kind in ("trapezoid", "trap", "трапеции"):
        return trapezoid(max(n - 1, 1), a, b)
    if kind in ("simpson", "симпсон"):
        m = max(n - 1, 2)
        if m % 2:
            m += 1
        return simpson(m, a, b)
    if kind in ("gauss", "gauss-legendre", "гаусс"):
        return gauss_legendre(n, a, b)
    raise ValueError(f"неизвестный тип квадратуры: {kind!r}")


QUADRATURE_LABELS = {
    "trapezoid": "трапеции",
    "simpson": "Симпсон",
    "gauss": "Гаусс--Лежандр",
}
