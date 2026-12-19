def A(self, U: np.ndarray) -> np.ndarray:
    """Матрица :math:`w_j\\,\\mathcal K(x_i,t_j,U_j)`."""
    X, T = self._grid()
    return self.quad.weights[None, :] * self.problem.integrand(X, T, np.asarray(U, float))


def A_u(self, U: np.ndarray) -> np.ndarray:
    """Матрица :math:`w_j\\,\\partial_u\\mathcal K(x_i,t_j,U_j)`."""
    X, T = self._grid()
    return self.quad.weights[None, :] * self.problem.integrand_u(X, T, np.asarray(U, float))


def jacobian(self, U: np.ndarray) -> np.ndarray:
    """Аналитический якобиан :math:`J = I - \\lambda A_u(U)`."""
    return np.eye(self.n) - self.lam * self.A_u(U)
