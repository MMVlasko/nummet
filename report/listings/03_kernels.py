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
