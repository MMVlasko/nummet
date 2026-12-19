"""feq --- численное решение нелинейных интегральных уравнений второго рода.

Поддерживаются два класса уравнений:

* Гаммерштейн: :math:`u=f+\\lambda\\int K(x,t)g(t,u)dt`;
* Урысон:      :math:`u=f+\\lambda\\int K(x,t,u)dt`.

Модули
------
quadratures : трапеции, Симпсон, Гаусс--Лежандр (узлы и веса)
equations   : классы задач и тесты 1--5
nystrom     : дискретная система, невязка, якобиан, интерполянт
solvers     : M1 (Пикар), M2 (Ньютон), продолжение по параметру
metrics     : погрешности, наблюдаемые порядки, правило Рунге
plotting    : графики отчёта
"""

from .equations import (
    ALL_TESTS,
    BaseProblem,
    custom_problem,
    HammersteinProblem,
    UrysohnProblem,
    make_problem,
    test1,
    test2,
    test3,
    test4,
    test5_hammerstein,
    test5_urysohn,
)
from .metrics import (
    compare_interpolants,
    max_error_vs_exact,
    observed_orders,
    runge_estimate,
    solve_and_measure,
)
from .nystrom import NystromSystem
from .quadratures import (
    QUADRATURE_LABELS,
    Quadrature,
    gauss_legendre,
    make_quadrature,
    simpson,
    trapezoid,
)
from .solvers import SolveResult, continuation, newton, picard, solve

__all__ = [
    "Quadrature", "trapezoid", "simpson", "gauss_legendre", "make_quadrature",
    "QUADRATURE_LABELS",
    "BaseProblem", "HammersteinProblem", "UrysohnProblem", "make_problem",
    "custom_problem",
    "test1", "test2", "test3", "test4", "test5_hammerstein", "test5_urysohn",
    "ALL_TESTS",
    "NystromSystem",
    "SolveResult", "picard", "newton", "solve", "continuation",
    "max_error_vs_exact", "observed_orders", "runge_estimate",
    "compare_interpolants", "solve_and_measure",
]

__version__ = "2.0.0"
