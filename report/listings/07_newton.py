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
