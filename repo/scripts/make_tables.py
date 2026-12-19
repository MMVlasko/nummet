#!/usr/bin/env python3
"""Генерация LaTeX-таблиц отчёта из CSV, созданных run_experiments.py.

Числа в отчёт не вбиваются вручную: все таблицы строятся из
``results/*.csv``, что гарантирует согласованность текста и таблиц.

Запуск::

    python scripts/make_tables.py --results results --out ../report/tables
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List

STATE = {0: "целевая", 1: "другая", 2: "расходится"}
CLASS = {"hammerstein": "Г", "urysohn": "У"}


# ----------------------------------------------------------------------
def fnum(x, digits: int = 2) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "---"
    if not math.isfinite(v):
        return "---"
    return f"{v:.{digits}f}"


def sci(x, digits: int = 2) -> str:
    """Число в виде LaTeX: 3.43e-3 -> $3.43\\cdot10^{-3}$."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "---"
    if not math.isfinite(v):
        return "---"
    if v == 0.0:
        return "$0$"
    if 0.1 <= abs(v) < 1e4:
        return "$" + f"{v:.{digits}f}".rstrip("0").rstrip(".") + "$"
    exp = int(math.floor(math.log10(abs(v))))
    mant = v / 10.0 ** exp
    if abs(mant) >= 10.0:
        mant /= 10.0
        exp += 1
    if round(abs(mant), digits) >= 10.0:
        mant = math.copysign(1.0, mant)
        exp += 1
    if exp == 0:
        return f"${mant:.{digits}f}$"
    return f"${mant:.{digits}f}\\cdot10^{{{exp}}}$"


def yn(x) -> str:
    return "да" if str(x).strip() in ("1", "True", "true") else "нет"


def read_csv(path: str) -> List[Dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def write(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)
    return path


def _head(caption: str, label: str, cols: str, header: List[str], tabcolsep: str = "4pt"):
    out = [
        r"\begin{table}[htbp]\centering\small",
        rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}",
        rf"\caption{{{caption}}}\label{{{label}}}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
    ]
    return out


TAIL = [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]


# ----------------------------------------------------------------------
def table_bounds(rows: List[Dict[str, str]]) -> str:
    out = _head(
        r"Условия сжатия и границы сходимости итерации Пикара: сравнение "
        r"достаточного условия из теорем~\ref{th:ham} и~\ref{th:ury} с точной "
        r"границей через спектральный радиус",
        "tab:bounds", "lcccccc",
        [r"Тест", r"$L$ или $L_K$", r"$M$", r"$|\lambda|_{\text{дост}}$",
         r"$|\lambda|^{*}$", r"$|\lambda|_{\text{набл}}$",
         r"$|\lambda|_{\text{др.}}$"])
    for r in rows:
        out.append(
            f"{r['test']} & {float(r['lip_const']):.3f} & {fnum(r['kernel_sup'], 2)} & "
            f"{fnum(r['lambda_sufficient'], 3)} & {fnum(r['lambda_critical'], 3)} & "
            f"{fnum(r['lambda_observed'], 2)} & {fnum(r['lambda_other_branch'], 2)} \\\\"
        )
    return "\n".join(out + TAIL)


def table_jacobian(rows: List[Dict[str, str]]) -> str:
    by: Dict[str, Dict[float, str]] = {}
    for r in rows:
        by.setdefault(r["case"], {})[float(r["eps"])] = r["max_abs_diff"]
    cases = list(by)
    eps = sorted(by[cases[0]], reverse=True)
    out = _head(
        r"Проверка аналитического якобиана центральной разностью: "
        r"$\max_{ik}|J^{\text{ан}}_{ik}-J^{\text{кр}}_{ik}|$ на случайных векторах "
        r"$U$ (по 5 испытаний, $N=16$)",
        "tab:jac", "c" + "c" * len(cases),
        [r"$\varepsilon$"] + [c.split(" (")[0] for c in cases])
    for e in eps:
        exp = int(round(math.log10(e)))
        out.append(f"$10^{{{exp}}}$ & " + " & ".join(sci(by[c][e], 1) for c in cases) + r" \\")
    return "\n".join(out + TAIL)


def table_runge5(rows: List[Dict[str, str]]) -> str:
    out = _head(
        r"Тест 5: сходимость по сгущению сетки, $\|u_h-u_{h/2}\|_\infty$ "
        r"и наблюдаемый порядок $p$ при $\lambda=0{,}5$",
        "tab:runge5", "llcccc",
        [r"Тест", r"Квадратура", r"$N$", r"$h$", r"$\|u_h-u_{h/2}\|_\infty$", r"$p$"])
    prev_test, prev_q = None, None
    for r in rows:
        key = (r["test"], r["quadrature"])
        first_in_group = key != (prev_test, prev_q)
        if prev_test is not None and first_in_group:
            out.append(r"\midrule" if r["test"] != prev_test else r"\addlinespace[2pt]")
        test_lbl = r["test"] if r["test"] != prev_test else ""
        quad_lbl = r["quadrature"] if first_in_group else ""
        prev_test, prev_q = key
        d = float(r["diff_norm"]) if r["diff_norm"] not in ("nan", "") else None
        p_s = "---"
        if d is not None and not math.isnan(d):
            same = [x for x in rows if x["test"] == r["test"]
                    and x["quadrature"] == r["quadrature"]]
            idx = same.index(r)
            if idx > 0:
                d0 = float(same[idx - 1]["diff_norm"])
                if d0 > 0 and d > 0:
                    h0, h1 = float(same[idx - 1]["h"]), float(r["h"])
                    p_s = f"{math.log(d0 / d) / math.log(h0 / h1):.2f}"
        out.append(
            f"{test_lbl} & {quad_lbl} & {r['N']} & {float(r['h']):.4f} & "
            f"{sci(d) if d is not None else '---'} & {p_s} \\\\"
        )
    return "\n".join(out + TAIL)


def table_err14(rows: List[Dict[str, str]]) -> str:
    by: Dict[str, Dict[int, Dict[str, str]]] = {}
    for r in rows:
        by.setdefault(r["test"], {}).setdefault(int(r["N"]), {})[r["quadrature"]] = r
    out = _head(
        r"Погрешность относительно точного решения "
        r"$\max_i|u_h(x_i)-u(x_i)|$ при $\lambda=0{,}5$: трапеции и "
        r"квадратура Гаусса--Лежандра",
        "tab:err14", "lcccccc",
        [r"Тест", r"$N$", r"$h$", r"$e_h$ (трапеции)", r"$p$",
         r"$e_h$ (Гаусс)", r"$e_h$ (Симпсон)"])
    for test, dictn in by.items():
        Ns = sorted(dictn)
        prev = None
        for i, n in enumerate(Ns):
            cells = dictn[n]
            trap = cells.get("трапеции")
            if trap is None:
                continue
            e = float(trap["error_inf"])
            p_s = "---"
            if prev is not None and e > 0 and prev[1] > 0:
                p_s = f"{math.log(prev[1] / e) / math.log(prev[0] / float(trap['h'])):.2f}"
            prev = (float(trap["h"]), e)
            g = cells.get("Гаусс--Лежандр")
            s = cells.get("Симпсон")
            out.append(
                f"{test if i == 0 else ''} & {n} & {float(trap['h']):.4f} & "
                f"{sci(e)} & {p_s} & "
                f"{sci(g['error_inf']) if g else '---'} & "
                f"{sci(s['error_inf']) if s else '---'} \\\\"
            )
        out.append(r"\addlinespace[3pt]")
    return "\n".join(out[:-1] + TAIL)


def table_m1m2(rows: List[Dict[str, str]]) -> str:
    out = [
        r"\begin{table}[htbp]\centering\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\caption{Сравнение M1 и M2 при $N=64$: итерации $k$, время $t$ (мс), "
        r"погрешность $e_h$ и продолжение по параметру}\label{tab:m1m2}",
        r"\begin{tabular}{lccccccccc}",
        r"\toprule",
        r" & & & \multicolumn{3}{c}{M1: Пикар} & \multicolumn{3}{c}{M2: Ньютон} & \\",
        r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
        r"Тест & $\lambda$ & $\rho$ & $k$ & $t$ & $e_h$ & $k$ & $t$ & $e_h$ & "
        r"продолж. $e_h$ \\",
        r"\midrule",
    ]
    prev = None
    for r in rows:
        if prev is not None and r["test"] != prev:
            out.append(r"\midrule")
        prev = r["test"]
        out.append(
            f"{r['test']} & {float(r['lambda']):g} & {float(r['rho']):.2f} & "
            f"{r['m1_iters']} & {float(r['m1_time_ms']):.2f} & {sci(r['m1_error'])} & "
            f"{r['m2_iters']} & {float(r['m2_time_ms']):.2f} & {sci(r['m2_error'])} & "
            f"{sci(r['cont_error'])} \\\\"
        )
    return "\n".join(out + TAIL)


def table_boundary(rows: List[Dict[str, str]]) -> str:
    by: Dict[str, List[Dict[str, str]]] = {}
    for r in rows:
        by.setdefault(r["test"], []).append(r)
    out = _head(
        r"Поведение итерации Пикара при росте $\lambda$ ($N=64$, трапеции): "
        r"$\rho$ --- аналитический спектральный радиус на целевой ветви, "
        r"$k$ --- число итераций",
        "tab:boundary", "lcccc",
        [r"Тест", r"$\lambda$", r"$\rho(\lambda)$", r"результат M1", r"$k$"],
        tabcolsep="5pt")
    for test, rs in by.items():
        # lambda* = 1/rho_unit: восстанавливаем из первой строки rho = rho_unit*lam
        r0 = rs[0]
        rho_unit = float(r0["rho_analytic"]) / float(r0["lambda"])
        lam_c = 1.0 / rho_unit
        targets = [0.2, 0.4, 0.6, 0.8, 0.95, 1.0, 1.05, 1.2]
        chosen, used = [], set()
        for t in targets:
            best = min(rs, key=lambda r: abs(float(r["lambda"]) - t * lam_c))
            if best["lambda"] not in used:
                chosen.append(best)
                used.add(best["lambda"])
        chosen.sort(key=lambda r: float(r["lambda"]))
        for i, r in enumerate(chosen):
            out.append(
                f"{test if i == 0 else ''} & {float(r['lambda']):g} & "
                f"{float(r['rho_analytic']):.3f} & {STATE[int(r['state'])]} & "
                f"{r['picard_iters']} \\\\"
            )
        out.append(r"\addlinespace[3pt]")
    return "\n".join(out[:-1] + TAIL)


def table_test5limit(rows: List[Dict[str, str]]) -> str:
    out = _head(
        r"Тест 5: граница сходимости итерации Пикара (аналитического "
        r"спектрального радиуса нет, значения получены сканированием по "
        r"$\lambda$ с шагом $0{,}05$)",
        "tab:test5limit", "lcccccc",
        [r"Тест", r"$L$ или $L_K$", r"$|\lambda|_{\text{дост}}$",
         r"$|\lambda|_{\text{набл}}$", r"$\rho$", r"$k$", r"отказ при"])
    for r in rows:
        lip = "1" if r["class"] == "hammerstein" else "1"
        out.append(
            f"{r['test']} & {lip} & {fnum(r['lambda_sufficient'], 2)} & "
            f"{fnum(r['lambda_observed'], 2)} & {fnum(r['rho_observed'], 3)} & "
            f"{r['picard_iters']} & {fnum(r['lambda_fail'], 2)} \\\\"
        )
    return "\n".join(out + TAIL)


def table_noise(rows: List[Dict[str, str]]) -> str:
    out = _head(
        r"Устойчивость к возмущению свободного члена: $\delta=10^{-6}$ "
        r"относительно $\|f\|_\infty$, $\rho$ --- спектральный радиус на целевой ветви",
        "tab:noise", "lcccccc",
        [r"Класс", r"$\lambda$", r"$\rho$", r"$\|\delta u\|_\infty$",
         r"$\|\delta f\|_\infty$", r"$\|\delta u\|/\|\delta f\|$",
         r"$1/(1-\rho)$"])
    for r in rows:
        out.append(
            f"{'Гаммерштейн' if r['class'] == 'hammerstein' else 'Урысон'} & "
            f"{float(r['lambda']):g} & {float(r['rho']):.3f} & "
            f"{sci(r['delta_u_inf'])} & {sci(r['delta_f_inf'])} & "
            f"{float(r['amplification']):.2f} & {float(r['theory']):.1f} \\\\"
        )
    return "\n".join(out + TAIL)


def table_cont(rows: List[Dict[str, str]]) -> str:
    out = _head(
        r"Продолжение по параметру: «холодный» старт $u_0=f$ против "
        r"адаптивного продолжения от $\lambda=0{,}05$",
        "tab:cont", "lcccccc",
        [r"Тест", r"$\lambda$", r"$e_h$ (холодный)", r"$e_h$ (продолжение)",
         r"шагов", r"итераций M2", r"отношение"])
    for r in rows:
        ratio = "---"
        try:
            a, b = float(r["cold_error"]), float(r["cont_error"])
            if b > 0 and math.isfinite(a):
                ratio = f"{a / b:.0f}$\\times$"
        except (ValueError, ZeroDivisionError):
            pass
        out.append(
            f"{r['test']} & {float(r['lambda']):g} & {sci(r['cold_error'])} & "
            f"{sci(r['cont_error'])} & {r['cont_steps']} & "
            f"{r['cont_total_iters']} & {ratio} \\\\"
        )
    return "\n".join(out + TAIL)


# ----------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="CSV -> LaTeX tables")
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="../report/tables")
    args = ap.parse_args()
    R, O = args.results, args.out

    jobs = {
        "tab_bounds.tex": ("table_bounds.csv", table_bounds),
        "tab_jac.tex": ("table_jacobian.csv", table_jacobian),
        "tab_runge5.tex": ("table_runge5.csv", table_runge5),
        "tab_err14.tex": ("table_err14.csv", table_err14),
        "tab_m1m2.tex": ("table_m1m2.csv", table_m1m2),
        "tab_boundary.tex": ("table_boundary.csv", table_boundary),
        "tab_noise.tex": ("table_noise.csv", table_noise),
        "tab_cont.tex": ("table_continuation.csv", table_cont),
        "tab_test5limit.tex": ("table_test5_limit.csv", table_test5limit),
    }
    for name, (csv_name, func) in jobs.items():
        path = os.path.join(R, csv_name)
        if not os.path.exists(path):
            print(f"!! нет файла {path}")
            continue
        write(os.path.join(O, name), func(read_csv(path)))
        print("записано:", os.path.join(O, name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
