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
