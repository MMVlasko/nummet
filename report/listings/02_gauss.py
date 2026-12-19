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
