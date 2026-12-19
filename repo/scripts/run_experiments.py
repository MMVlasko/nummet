#!/usr/bin/env python3
"""Вычислительные эксперименты курсовой работы (раздел 7 ТЗ).

Скрипт последовательно выполняет шесть экспериментов и сохраняет

* ``results/*.csv``  --- таблицы для отчёта;
* ``results/*.json`` --- данные для графиков;
* ``figures/*.pdf``  --- рисунки.

Запуск::

    python scripts/run_experiments.py --out results --figures figures
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Dict, List

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from feq import (  # noqa: E402
    NystromSystem,
    make_problem,
    make_quadrature,
    newton,
    observed_orders,
    picard,
    test1,
    test2,
    test3,
    test4,
    test5_hammerstein,
    test5_urysohn,
    trapezoid,
)
from feq import plotting  # noqa: E402
from feq.metrics import compare_interpolants, runge_estimate  # noqa: E402
from feq.solvers import track_branch  # noqa: E402

TOL = 1e-10
NODES = 64                      # рабочая сетка для сравнения методов
STATE_TARGET, STATE_OTHER, STATE_DIVERGED = 0, 1, 2
QMARK = {"trapezoid": "трапеции", "simpson": "Симпсон", "gauss": "Гаусс--Лежандр"}
TESTS14 = [("test1", test1, "Тест 1", "hammerstein"),
           ("test2", test2, "Тест 2", "hammerstein"),
           ("test3", test3, "Тест 3", "urysohn"),
           ("test4", test4, "Тест 4", "urysohn")]
TESTS5 = [("test5a", test5_hammerstein, "Тест 5а", "hammerstein"),
          ("test5b", test5_urysohn, "Тест 5б", "urysohn")]


# ----------------------------------------------------------------------
# Утилиты
# ----------------------------------------------------------------------
def _timeit(func, repeats: int = 3):
    """Минимальное время из ``repeats`` запусков: ``(результат, время)``."""
    res, times = None, []
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = func()
        times.append(time.perf_counter() - t0)
    return res, float(min(times))


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "nan"
        if v == 0:
            return "0"
        if abs(v) < 1e-4 or abs(v) >= 1e5:
            return f"{v:.6e}"
        return f"{v:.6f}".rstrip("0").rstrip(".")
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    return str(v)


def _write_csv(path: str, header: List[str], rows: List[List]) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow([_fmt(v) for v in row])
    return path


def _json_default(obj):
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"не сериализуется: {type(obj)}")


def _write_json(path: str, data: Dict) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=1, default=_json_default)
    return path


def _solve_newton(system, tol=TOL, max_iter=100, u0=None):
    res = newton(system, tol=tol, max_iter=max_iter, u0=u0)
    if not res.converged:
        res = newton(system, tol=tol, max_iter=max_iter, u0=u0, line_search=True)
    return res


# ----------------------------------------------------------------------
# E1. Проверка якобиана конечными разностями
# ----------------------------------------------------------------------
def experiment_jacobian(out: str, figdir: str) -> Dict:
    print("[E1] проверка якобиана ...")
    rng = np.random.default_rng(2024)
    eps_list = [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
    cases = [("hammerstein", test2, 0.7, 15, "Гаммерштейн (тест 2)"),
             ("urysohn", test4, 0.7, 15, "Урысон (тест 4)")]
    rows, payload = [], {}

    for kind, maker, lam, n_int, title in cases:
        prob = maker(lam)
        system = NystromSystem.build(prob, trapezoid(n_int))
        errs = []
        for eps in eps_list:
            worst = 0.0
            for _ in range(5):
                U = system.F + 0.3 * rng.standard_normal(system.n)
                J = system.jacobian(U)
                Jfd = np.zeros_like(J)
                for j in range(system.n):
                    e = np.zeros(system.n)
                    e[j] = eps
                    Jfd[:, j] = (system.residual(U + e) - system.residual(U - e)) / (2 * eps)
                worst = max(worst, float(np.max(np.abs(J - Jfd))))
            errs.append(worst)
            rows.append([title, eps, worst])
            print(f"    {title:24s} eps={eps:.0e}: max|J_an-J_fd| = {worst:.3e}")
        payload[kind] = {
            "eps": eps_list,
            "error": errs,
            "label": title,
            "title": f"{title}, N={system.n}",
            "scale": float(np.median([e / p for e, p in zip(errs, eps_list)])),
        }

    _write_csv(os.path.join(out, "table_jacobian.csv"),
               ["case", "eps", "max_abs_diff"], rows)
    plotting.fig_jacobian(payload, os.path.join(figdir, "fig2_jacobian.pdf"))
    _write_json(os.path.join(out, "fig2_jacobian.json"), payload)
    return payload


# ----------------------------------------------------------------------
# E2. Сходимость по сетке
# ----------------------------------------------------------------------
def experiment_convergence(out: str, figdir: str) -> Dict:
    print("[E2] сходимость по сетке ...")
    Ns = [8, 16, 32, 64, 128]
    lam = 0.5
    data: Dict = {"profiles": {}}
    rows5, rows14 = [], []

    # --- тест 5: правило Рунге (точного решения нет)
    for key, maker, label, kind in TESTS5:
        data[key] = {"kind": kind, "title": label}
        for qkind in ("trapezoid", "simpson", "gauss"):
            prev = None
            hs, diffs = [], []
            for N in Ns:
                quad = make_quadrature(qkind, N)
                prob = maker(lam)
                system = NystromSystem.build(prob, quad)
                res = _solve_newton(system, tol=1e-12)
                h = float(np.max(np.diff(quad.nodes)))
                diff = float("nan")
                if prev is not None:
                    _, diff = compare_interpolants(prev[0], prev[1], system, res.U)
                hs.append(h)
                diffs.append(diff)
                rows5.append([label, QMARK[qkind], N, h, diff, res.iterations, res.residual_inf])
                prev = (system, res.U)
                if key == "test5a" and qkind == "trapezoid" and N in (32, 64, 128):
                    x = np.linspace(0, 1, 300)
                    data["profiles"][f"N{N}"] = {
                        "x": x.tolist(), "u": system.interpolant(res.U, x).tolist()}
            orders = observed_orders(hs[1:], diffs[1:])
            data[key][qkind] = {"h": hs, "diff": diffs, "orders": orders,
                                "label": QMARK[qkind], "N": Ns}
            for N, d, o in zip(Ns[1:], diffs[1:], orders):
                print(f"    {label} {QMARK[qkind]:13s} N={N:4d}: "
                      f"||u_h-u_h/2||={d:.3e}  p={o:.2f}  e_R={runge_estimate(d):.2e}")

    # --- тесты 1-4: погрешность относительно точного решения
    for key, maker, label, kind in TESTS14:
        data[key] = {"kind": kind, "title": label}
        for qkind in ("trapezoid", "simpson", "gauss"):
            hs, errs = [], []
            for N in Ns:
                quad = make_quadrature(qkind, N)
                prob = maker(lam)
                system = NystromSystem.build(prob, quad)
                res = _solve_newton(system, tol=1e-13)
                err = system.error_inf(res.U)
                hs.append(float(np.max(np.diff(quad.nodes))))
                errs.append(err)
                rows14.append([label, QMARK[qkind], N, hs[-1], err, res.iterations, res.residual_inf])
            data[key][qkind] = {"h": hs, "err": errs, "orders": observed_orders(hs, errs),
                                "label": QMARK[qkind], "N": Ns}
            print(f"    {label} {QMARK[qkind]:13s} N=128: e={errs[-1]:.3e}  "
                  f"p={data[key][qkind]['orders'][-1]:.2f}")

    # --- профили решений для тестов 1-4
    x = np.linspace(0.0, 1.0, 200)
    fig1 = {}
    for key, maker, label, kind in TESTS14:
        prob = maker(lam)
        quad = trapezoid(32)
        system = NystromSystem.build(prob, quad)
        res = _solve_newton(system)
        fig1[key] = {
            "x": x.tolist(),
            "exact": prob.values_exact(x).tolist(),
            "nodes": system.nodes.tolist(),
            "numeric": res.U.tolist(),
            "N": 32, "kind": kind, "title": label,
        }

    _write_csv(os.path.join(out, "table_runge5.csv"),
               ["test", "quadrature", "N", "h", "diff_norm", "newton_iters", "residual_inf"], rows5)
    _write_csv(os.path.join(out, "table_err14.csv"),
               ["test", "quadrature", "N", "h", "error_inf", "newton_iters", "residual_inf"], rows14)
    plotting.fig_profiles(fig1, os.path.join(figdir, "fig1_profiles.pdf"))
    plotting.fig_convergence(data, os.path.join(figdir, "fig3_convergence.pdf"))
    plotting.fig_runge(data, os.path.join(figdir, "fig7_runge.pdf"))
    _write_json(os.path.join(out, "fig1_profiles.json"), fig1)
    _write_json(os.path.join(out, "fig3_convergence.json"), data)
    _write_json(os.path.join(out, "fig7_runge.json"), data)
    return data


# ----------------------------------------------------------------------
# E3. Сравнение M1 и M2
# ----------------------------------------------------------------------
def experiment_m1_vs_m2(out: str, figdir: str) -> Dict:
    print("[E3] сравнение M1 и M2 ...")
    lams = [0.1, 0.5, 1.0, 2.0]
    quad = trapezoid(NODES - 1)
    rows, hist = [], {"picard": [], "newton": []}
    timing = {"hammerstein": {"rho": [], "t_picard": [], "t_newton": []},
              "urysohn": {"rho": [], "t_picard": [], "t_newton": []}}

    for key, maker, label, kind in TESTS14:
        for lam in lams:
            prob = maker(lam)
            system = NystromSystem.build(prob, quad)
            rho = system.spectral_radius(prob.values_exact(system.nodes))

            res_p, t_p = _timeit(lambda: picard(system, tol=TOL, max_iter=3000))
            res_n, t_n = _timeit(lambda: newton(system, tol=TOL, max_iter=100))
            path = track_branch(maker(0.05), quad, lam, tol=1e-11, max_iter=60)
            res_c = path[-1][1] if path else None

            def err_of(r):
                if r is None or not r.converged:
                    return float("nan")
                return system.error_inf(r.U)

            rows.append([
                label, kind, lam, rho,
                res_p.iterations, t_p * 1e3, err_of(res_p), int(res_p.converged),
                res_n.iterations, t_n * 1e3, err_of(res_n), int(res_n.converged),
                res_n.cond_J,
                len(path), err_of(res_c), int(bool(path)),
            ])
            # время фиксируется и для несходящихся запусков: именно там
            # видно, во сколько обходится исчерпание k_max
            timing[kind]["rho"].append(rho)
            timing[kind]["t_picard"].append(t_p * 1e3)
            timing[kind]["t_newton"].append(t_n * 1e3)
            if lam in (0.5, 1.0) and key in ("test1", "test3"):
                hist["picard"].append({"lam": lam, "history": res_p.history,
                                       "test": label, "kind": kind})
                hist["newton"].append({"lam": lam, "history": res_n.history,
                                       "test": label, "kind": kind})
            print(f"    {label} lam={lam:4.1f}: M1 {res_p.iterations:4d} ит. "
                  f"({t_p*1e3:6.2f} мс, e={err_of(res_p):.2e}) | M2 {res_n.iterations:3d} ит. "
                  f"({t_n*1e3:5.2f} мс, e={err_of(res_n):.2e}) | прод. e={err_of(res_c):.2e}")

    _write_csv(os.path.join(out, "table_m1m2.csv"),
               ["test", "class", "lambda", "rho",
                "m1_iters", "m1_time_ms", "m1_error", "m1_converged",
                "m2_iters", "m2_time_ms", "m2_error", "m2_converged", "cond_J",
                "cont_steps", "cont_error", "cont_ok"], rows)
    plotting.fig_iterations(hist, os.path.join(figdir, "fig4_iterations.pdf"))
    plotting.fig_time(timing, os.path.join(figdir, "fig8_time.pdf"))
    _write_json(os.path.join(out, "fig4_iterations.json"), hist)
    _write_json(os.path.join(out, "fig8_time.json"), timing)
    return hist


# ----------------------------------------------------------------------
# E4. Граница сходимости итерации Пикара
# ----------------------------------------------------------------------
def experiment_picard_boundary(out: str, figdir: str) -> Dict:
    print("[E4] граница сходимости Пикара ...")
    quad = trapezoid(NODES - 1)
    payload, rows, summary = {}, [], []

    for key, maker, label, kind in TESTS14:
        p0 = maker(0.05)
        lam_max = float(min(4.0, 2.6 / p0.rho_unit))
        lams = [round(0.05 * k, 2) for k in range(1, int(round(lam_max / 0.05)) + 1)]
        rec = {"lam": [], "rho_analytic": [], "rho_numeric": [], "state": [],
               "iters": [], "error": [], "title": label, "kind": kind}

        last_target, first_other = None, None
        for lam in lams:
            prob = maker(lam)
            system = NystromSystem.build(prob, quad)
            res = picard(system, tol=TOL, max_iter=600)
            U_ex = prob.values_exact(system.nodes)
            err = (float(np.max(np.abs(res.U - U_ex)))
                   if np.all(np.isfinite(res.U)) else float("inf"))
            rho_num = (system.spectral_radius(res.U) if res.converged and np.all(np.isfinite(res.U))
                       else float("nan"))
            if res.converged and err < 5e-2:
                state = STATE_TARGET
                last_target = lam
            elif res.converged:
                state = STATE_OTHER
                if first_other is None:
                    first_other = lam
            else:
                state = STATE_DIVERGED

            rec["lam"].append(lam)
            rec["rho_analytic"].append(prob.rho_analytic(lam))
            rec["rho_numeric"].append(rho_num)
            rec["state"].append(state)
            rec["iters"].append(res.iterations)
            rec["error"].append(err if np.isfinite(err) else float("nan"))
            rows.append([label, kind, lam, prob.rho_analytic(lam), rho_num, state,
                         res.iterations, err, res.message])

        lam_crit = 1.0 / p0.rho_unit
        rec["lam_critical"] = lam_crit
        rec["lam_sufficient"] = float(p0.lambda_sufficient(p0.values_exact(quad.nodes)))
        payload[key] = rec
        summary.append([label, kind,
                        p0.lip_constant(p0.values_exact(quad.nodes)),
                        p0.kernel_sup_norm,
                        rec["lam_sufficient"], lam_crit, last_target or float("nan"),
                        first_other or float("nan")])
        print(f"    {label}: rho={p0.rho_unit:.4f}*lam -> lam_krit={lam_crit:.3f}, "
              f"достаточное {rec['lam_sufficient']:.3f}, наблюдаемое {last_target}, "
              f"другая ветвь с {first_other}")

    _write_csv(os.path.join(out, "table_boundary.csv"),
               ["test", "class", "lambda", "rho_analytic", "rho_numeric",
                "state", "picard_iters", "error", "message"], rows)
    _write_csv(os.path.join(out, "table_bounds.csv"),
               ["test", "class", "lip_const", "kernel_sup",
                "lambda_sufficient", "lambda_critical", "lambda_observed",
                "lambda_other_branch"], summary)
    plotting.fig_boundary(payload, os.path.join(figdir, "fig5_boundary.pdf"))
    _write_json(os.path.join(out, "fig5_boundary.json"), payload)
    return payload


# ----------------------------------------------------------------------
# E5. Устойчивость к возмущению свободного члена
# ----------------------------------------------------------------------
def experiment_noise(out: str, figdir: str) -> Dict:
    print("[E5] устойчивость к шуму ...")
    quad = trapezoid(NODES - 1)
    delta = 1e-6
    rng = np.random.default_rng(7)
    plan = {"hammerstein": (test2, [0.1, 0.3, 0.5, 0.7, 0.85]),
            "urysohn": (test4, [0.1, 0.2, 0.35, 0.5, 0.58])}
    payload = {k: {"lam": [], "amplification": [], "theory": []} for k in plan}
    rows, profile = [], {}

    for kind, (maker, lams) in plan.items():
        for lam in lams:
            prob = maker(lam)
            system = NystromSystem.build(prob, quad)
            clean = newton(system, tol=1e-12, max_iter=100)
            noise = rng.uniform(-1.0, 1.0, size=system.F.size)
            f_scale = float(np.max(np.abs(system.F)))
            system_noisy = NystromSystem(prob, quad, system.F + delta * f_scale * noise)
            noisy = newton(system_noisy, tol=1e-12, max_iter=100)

            du = float(np.max(np.abs(noisy.U - clean.U)))
            df = delta * f_scale
            ampl = du / df
            rho = prob.rho_analytic(lam)
            theory = 1.0 / max(1e-3, 1.0 - rho)
            rows.append([kind, lam, rho, du, df, ampl, theory, noisy.cond_J,
                         int(noisy.converged)])
            payload[kind]["lam"].append(lam)
            payload[kind]["amplification"].append(ampl)
            payload[kind]["theory"].append(theory)
            print(f"    {kind:11s} lam={lam:4.2f}: rho={rho:5.3f}  "
                  f"||du||/||df|| = {ampl:6.2f} (оценка 1/(1-rho)={theory:5.1f})")

            if lam == lams[0]:
                x = np.linspace(0.0, 1.0, 200)
                profile = {"x": x.tolist(), "exact": prob.values_exact(x).tolist(),
                           "nodes": system.nodes.tolist(), "noisy": noisy.U.tolist(),
                           "delta": delta, "test": "тест 2" if kind == "hammerstein" else "тест 4"}

    payload["profile"] = profile
    _write_csv(os.path.join(out, "table_noise.csv"),
               ["class", "lambda", "rho", "delta_u_inf", "delta_f_inf",
                "amplification", "theory", "cond_J", "converged"], rows)
    plotting.fig_noise(payload, os.path.join(figdir, "fig6_noise.pdf"))
    _write_json(os.path.join(out, "fig6_noise.json"), payload)
    return payload


# ----------------------------------------------------------------------
# E6. Продолжение по параметру: возврат на целевую ветвь
# ----------------------------------------------------------------------
def experiment_continuation(out: str, figdir: str) -> Dict:
    print("[E6] продолжение по параметру ...")
    quad = trapezoid(NODES - 1)
    rows, solved = [], {}

    for key, maker, label, kind in TESTS14:
        for lam in (1.0, 2.0):
            prob = maker(lam)
            system = NystromSystem.build(prob, quad)
            cold = newton(system, tol=1e-11, max_iter=100)
            path = track_branch(maker(0.05), quad, lam, tol=1e-11, max_iter=60)
            warm = path[-1][1] if path else None
            e_cold = system.error_inf(cold.U) if cold.converged else float("nan")
            e_warm = system.error_inf(warm.U) if warm is not None else float("nan")
            rows.append([label, kind, lam, int(cold.converged), cold.iterations,
                         e_cold, len(path), int(bool(path)),
                         sum(r.iterations for _, r in path), e_warm])
            print(f"    {label} lam={lam:.0f}: холодный старт e={e_cold:.2e}, "
                  f"продолжение ({len(path)} шагов) e={e_warm:.2e}")
            if lam == 2.0:
                x = np.linspace(0.0, 1.0, 200)
                solved[key] = {"x": x.tolist(),
                               "exact": prob.values_exact(x).tolist(),
                               "cold": system.interpolant(cold.U, x).tolist(),
                               "warm": (system.interpolant(warm.U, x).tolist()
                                        if warm is not None else [])}

    _write_csv(os.path.join(out, "table_continuation.csv"),
               ["test", "class", "lambda", "cold_converged", "cold_iters", "cold_error",
                "cont_steps", "cont_ok", "cont_total_iters", "cont_error"], rows)
    _write_json(os.path.join(out, "continuation_solutions.json"), solved)
    return solved


# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# E7. Стоимость одной итерации
# ----------------------------------------------------------------------
def experiment_cost(out: str, figdir: str) -> Dict:
    """Время одной итерации M1 и M2 в зависимости от N."""
    print("[E7] стоимость одной итерации ...")
    rows = []
    for n_nodes in (64, 128, 256, 512, 1024):
        prob = test1(0.5)
        system = NystromSystem.build(prob, trapezoid(n_nodes - 1))
        U = system.F + 0.1 * system.nodes

        t0 = time.perf_counter()
        for _ in range(20):
            system.phi(U)
        t1 = (time.perf_counter() - t0) / 20

        t0 = time.perf_counter()
        for _ in range(10):
            np.linalg.solve(system.jacobian(U), system.residual(U))
        t2 = (time.perf_counter() - t0) / 10

        rows.append([n_nodes, t1 * 1e3, t2 * 1e3, t2 / t1, n_nodes / 3.0])
        print(f"    N={n_nodes:5d}: M1 {t1*1e3:8.3f} мс, M2 {t2*1e3:8.3f} мс, "
              f"отношение {t2/t1:5.2f}")
    _write_csv(os.path.join(out, "table_cost.csv"),
               ["N", "t_picard_ms", "t_newton_ms", "ratio", "N_over_3"], rows)
    return {"rows": rows}


# ----------------------------------------------------------------------
# E8. Граница сходимости Пикара для теста 5 (аналитики нет)
# ----------------------------------------------------------------------
def experiment_test5_limit(out: str, figdir: str) -> Dict:
    """Сканирование по lambda: где итерация Пикара перестаёт сходиться."""
    print("[E8] граница сходимости для теста 5 ...")
    quad = trapezoid(63)
    rows, info = [], {}
    for key, maker, label, kind in TESTS5:
        prob0 = maker(0.05)
        lam_suff = float(prob0.lambda_sufficient(prob0.values_exact(quad.nodes)))
        last, rho_last, it_last, first_fail = None, float("nan"), 0, None
        for lam in [round(0.05 * k, 2) for k in range(1, 61)]:
            prob = maker(lam)
            system = NystromSystem.build(prob, quad)
            res = picard(system, tol=TOL, max_iter=3000)
            if res.converged:
                last = lam
                rho_last = system.spectral_radius(res.U)
                it_last = res.iterations
            else:
                first_fail = lam
                break
        rows.append([label, kind, lam_suff, last, rho_last, it_last, first_fail])
        info[key] = {"lam_suff": lam_suff, "lam_obs": last, "rho": rho_last}
        print(f"    {label}: достаточное условие lam<{lam_suff:.2f}, "
              f"наблюдаемое lam={last} (rho={rho_last:.3f}), отказ при {first_fail}")
    _write_csv(os.path.join(out, "table_test5_limit.csv"),
               ["test", "class", "lambda_sufficient", "lambda_observed",
                "rho_observed", "picard_iters", "lambda_fail"], rows)
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Вычислительные эксперименты")
    ap.add_argument("--out", default="results")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--only", default="all", help="all | 1 | 2 | ... | 1,2,3")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.figures, exist_ok=True)

    todo = {"1", "2", "3", "4", "5", "6", "7", "8"} if args.only == "all" else set(args.only.split(","))
    t0 = time.perf_counter()
    if "1" in todo:
        experiment_jacobian(args.out, args.figures)
    if "2" in todo:
        experiment_convergence(args.out, args.figures)
    if "3" in todo:
        experiment_m1_vs_m2(args.out, args.figures)
    if "4" in todo:
        experiment_picard_boundary(args.out, args.figures)
    if "5" in todo:
        experiment_noise(args.out, args.figures)
    if "6" in todo:
        experiment_continuation(args.out, args.figures)
    if "7" in todo:
        experiment_cost(args.out, args.figures)
    if "8" in todo:
        experiment_test5_limit(args.out, args.figures)



    print(f"\nГотово за {time.perf_counter() - t0:.1f} с.")
    print(f"Таблицы: {os.path.abspath(args.out)}")
    print(f"Графики: {os.path.abspath(args.figures)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
