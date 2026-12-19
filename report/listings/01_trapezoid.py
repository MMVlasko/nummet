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
