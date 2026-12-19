@pytest.mark.parametrize("maker", [make_test1, make_test2, make_test3, make_test4,
                                   make_test5a, make_test5b])
def test_jacobian_matches_finite_differences_random(maker):
    rng = np.random.default_rng(11)
    prob = maker(0.7)
    system = NystromSystem.build(prob, trapezoid(15))
    U = system.F + 0.3 * rng.standard_normal(system.n)
    J = system.jacobian(U)
    eps = 1e-6
    Jfd = np.zeros_like(J)
    for j in range(system.n):
        e = np.zeros(system.n)
        e[j] = eps
        Jfd[:, j] = (system.residual(U + e) - system.residual(U - e)) / (2 * eps)
    assert np.allclose(J, Jfd, atol=1e-7), np.max(np.abs(J - Jfd))
