@classmethod
def build(cls, problem: BaseProblem, quad: Quadrature) -> "NystromSystem":
    x = quad.nodes
    if x[0] < problem.a - 1e-14 or x[-1] > problem.b + 1e-14:
        raise ValueError("узлы квадратуры выходят за отрезок [a, b]")
    F = np.asarray(problem.f(x), dtype=float)
    if F.shape != x.shape:
        F = np.broadcast_to(F, x.shape).copy()
    return cls(problem=problem, quad=quad, F=F)
