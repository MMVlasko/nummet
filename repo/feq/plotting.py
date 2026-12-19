"""Построение графиков отчёта из данных, сохранённых в ``results/*.json``.

Все функции принимают только массивы/словари, поэтому рисунки можно
перестроить без повторных расчётов. Стиль фиксирован.

Замечание: mathtext matplotlib не поддерживает ``\\big``/``\\Big``, поэтому в
подписях используются только ``\\left(``/``\\right)`` и ``\\cdot``.
"""

from __future__ import annotations

import os
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def _plain_log_axis(ax, axis: str = "y") -> None:
    """Логарифмическая ось с обычными числами вместо «10^0».

    Matplotlib на узком диапазоне (например, 0.7--150 мс) выбирает
    экспоненциальный формат с множителем «$\times10^0$», который в отчёте
    читается плохо. Здесь подписи заменяются обычной записью.
    """
    lab = FuncFormatter(lambda v, pos: f"{v:g}")
    if axis in ("y", "both"):
        ax.yaxis.set_major_formatter(lab)
        ax.yaxis.set_minor_formatter(NullFormatter())
    if axis in ("x", "both"):
        ax.xaxis.set_major_formatter(lab)
        ax.xaxis.set_minor_formatter(NullFormatter())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "legend.frameon": False,
    "lines.markersize": 4.5,
    "lines.linewidth": 1.6,
})

C_H = "#1f4e79"      # Гаммерштейн
C_U = "#b03000"      # Урысон
C_EX = "#c00000"
C_G = "#2e7d32"
C_OR = "#e08a00"
C_GRAY = "#555555"

RHO_LABEL = r"$\rho\left(\lambda A_u(u^*)\right)$"


def _h_axis(ax, hvals) -> None:
    """Ось шага ``h``: подписи в обычной записи без «2 x 10^-2».

    Значения ``h`` в экспериментах не кратны степени десяти, поэтому
    LogLocator по умолчанию подписывает их экспоненциальной записью с
    множителем, и подписи сливаются. Здесь метки ставятся ровно в точки
    данных с тремя значащими цифрами.
    """
    ticks = sorted({round(float(v), 6) for v in hvals if v > 0})
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{v:.3g}" for v in ticks])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _save(fig, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def _legend(ax, **kw):
    kw.setdefault("fontsize", 8.0)
    ax.legend(frameon=True, facecolor="white", framealpha=0.88,
              edgecolor="none", **kw)


# ----------------------------------------------------------------------
def fig_profiles(data: Dict, path: str) -> str:
    """Точное и численное решения для тестов 1--4 (панели 2x2)."""
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6))
    keys = ["test1", "test2", "test3", "test4"]
    for ax, key in zip(axes.ravel(), keys):
        d = data[key]
        ax.plot(np.asarray(d["x"]), np.asarray(d["exact"]), color=C_EX, lw=2.4,
                label="точное решение")
        ax.plot(np.asarray(d["nodes"]), np.asarray(d["numeric"]), "o",
                mfc="none", ms=4.2,
                color=C_H if d["kind"] == "hammerstein" else C_U,
                label=f"Нистрём, N={d['N']}")
        ax.set_title(d["title"], fontsize=9)
        ax.set_xlabel("$x$")
        ax.set_ylabel("$u(x)$")
        _legend(ax, loc="best")
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_jacobian(data: Dict, path: str) -> str:
    """Сходимость аналитического якобиана к конечно-разностному по eps."""
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    for ax, key in zip(axes, ("hammerstein", "urysohn")):
        d = data[key]
        eps = np.asarray(d["eps"])
        ax.loglog(eps, np.asarray(d["error"]), "o-", color=C_H if key == "hammerstein" else C_U,
                  label=d["label"])
        ax.loglog(eps, eps * d["scale"], ":", color=C_GRAY, lw=1.2,
                  label=r"наклон $\propto\varepsilon$")
        ax.set_xlabel(r"шаг конечных разностей $\varepsilon$")
        ax.set_ylabel(r"$\max_{ik}|J^{\mathrm{an}}_{ik}-J^{\mathrm{fd}}_{ik}|$")
        ax.set_title(d["title"], fontsize=9)
        _legend(ax, loc="best")
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_convergence(data: Dict, path: str) -> str:
    """Сходимость по сетке: тест 5 (оба класса) и тесты 1--4."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))

    ax = axes[0]
    for key, color, marker, label in (
        ("test5a", C_H, "o-", "тест 5а (Гаммерштейн)"),
        ("test5b", C_U, "s-", "тест 5б (Урысон)"),
    ):
        d = data[key]["trapezoid"]
        h = np.asarray(d["h"], dtype=float)
        diff = np.asarray(d["diff"], dtype=float)
        ax.loglog(h, diff, marker, color=color, label=label, mfc="none")
    d = data["test5a"]["trapezoid"]
    h = np.asarray(d["h"], float)
    diff = np.asarray(d["diff"], float)
    hh = np.array([h[1], h[len(h) // 2]])
    ax.loglog(hh, diff[1] / h[1] ** 2 * hh ** 2, ":", color=C_GRAY, lw=1.2)
    ax.annotate(r"$\propto h^2$", xy=(hh[-1], diff[1] / h[1] ** 2 * hh[-1] ** 2),
                xytext=(6, 8), textcoords="offset points", color=C_GRAY, fontsize=8.5)
    _h_axis(ax, [h for key in ("test5a", "test5b")
                 for h in data[key]["trapezoid"]["h"]])
    ax.set_xlabel("эффективный шаг $h$")
    ax.set_ylabel(r"$\|u_h-u_{h/2}\|_\infty$")
    ax.set_title("Тест 5: сгущение сетки (трапеции)", fontsize=9)
    _legend(ax, loc="lower right")

    ax = axes[1]
    for key, color, marker, label in (
        ("test1", C_H, "o-", "тест 1"), ("test2", C_H, "s--", "тест 2"),
        ("test3", C_U, "^-", "тест 3"), ("test4", C_U, "v--", "тест 4"),
    ):
        d = data[key]["trapezoid"]
        h = np.asarray(d["h"], float)
        e = np.asarray(d["err"], float)
        ax.loglog(h, e, marker, color=color, label=label, mfc="none")
    _h_axis(ax, data["test1"]["trapezoid"]["h"])
    ax.set_xlabel("шаг сетки $h$")
    ax.set_ylabel(r"$\max_i|u_h(x_i)-u(x_i)|$")
    ax.set_title("Тесты 1--4: погрешность относительно точного решения", fontsize=9)
    _legend(ax, loc="lower right", ncol=2)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_iterations(data: Dict, path: str) -> str:
    """История шагов M1 и M2 для обоих классов."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    for ax, method, title in zip(axes, ("picard", "newton"),
                                 ("M1: итерация Пикара", "M2: метод Ньютона")):
        for item in data[method]:
            hist = np.asarray(item["history"], float)
            hist = np.where(hist > 0, hist, np.nan)
            color = C_H if item["kind"] == "hammerstein" else C_U
            ax.semilogy(np.arange(1, hist.size + 1), hist,
                        "o-" if item["kind"] == "hammerstein" else "s--",
                        ms=3.2, color=color,
                        label=f"{item['test']}, $\\lambda={item['lam']:g}$")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("номер итерации $k$")
        ax.set_ylabel(r"$\|U^{(k)}-U^{(k-1)}\|_\infty$")
        _legend(ax, loc="best")
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_boundary(data: Dict, path: str) -> str:
    """rho(lambda) и фактическое поведение M1 для тестов 1--4."""
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.2))
    for ax, key in zip(axes.ravel(), ("test1", "test2", "test3", "test4")):
        d = data[key]
        lam = np.asarray(d["lam"], float)
        rho = np.asarray(d["rho_analytic"], float)
        rho_n = np.asarray(d["rho_numeric"], float)
        state = np.asarray(d["state"], int)

        ax.plot(lam, rho, "-", color=C_H if d["kind"] == "hammerstein" else C_U,
                lw=1.8, label=r"$\rho(\lambda)$ (аналитика)")
        ax.axhline(1.0, color=C_EX, ls="--", lw=1.1, label=r"порог $\rho=1$")
        for code, marker, color, label in (
            (0, "o", C_G, "сходится к целевой ветви"),
            (1, "s", C_OR, "сходится к другой ветви"),
            (2, "X", C_EX, "расходится"),
        ):
            m = state == code
            if np.any(m):
                ax.plot(lam[m], rho_n[m], marker, ls="none", color=color,
                        ms=5.0, label=label)
        lam_s = d.get("lam_sufficient")
        if lam_s and np.isfinite(lam_s):
            ax.axvspan(0, min(lam_s, float(np.max(lam))), color=C_G, alpha=0.10)
            ax.annotate("достаточное\nусловие", xy=(min(lam_s, float(np.max(lam))) / 2,
                        0.10 * float(np.max(rho))),
                        ha="center", fontsize=7, color=C_G)
        ax.set_title(d["title"], fontsize=9)
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(RHO_LABEL)
        ax.set_ylim(0, 1.12 * float(np.max(rho)))
        _legend(ax, loc="upper left", fontsize=6.6)
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_noise(data: Dict, path: str) -> str:
    """Чувствительность к возмущению f для обоих классов."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))
    ax = axes[0]
    for key, color, marker, label in (
        ("hammerstein", C_H, "o-", "Гаммерштейн"),
        ("urysohn", C_U, "s-", "Урысон"),
    ):
        d = data[key]
        ax.semilogy(d["lam"], d["amplification"], marker, color=color, label=label)
        ax.semilogy(d["lam"], d["theory"], ":", color=color, lw=1.1,
                    label=f"{label}: $1/(1-\\rho)$")
    ax.set_xlabel(r"$\lambda$")
    _plain_log_axis(ax, "y")
    ax.set_ylabel(r"$\|\delta u\|_\infty/\|\delta f\|_\infty$")
    ax.set_title("Коэффициент усиления шума", fontsize=9)
    _legend(ax, loc="best", fontsize=7)

    ax = axes[1]
    d = data["profile"]
    ax.plot(np.asarray(d["x"]), np.asarray(d["exact"]), color=C_EX, lw=2.4,
            label="точное решение")
    ax.plot(np.asarray(d["nodes"]), np.asarray(d["noisy"]), "o", mfc="none",
            ms=4.2, color=C_H, label=rf"решение при шуме $\delta={d['delta']:g}$")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x)$")
    ax.set_title(f"Влияние шума в $f$ ({d['test']})", fontsize=9)
    _legend(ax, loc="best")
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_runge(data: Dict, path: str) -> str:
    """Правило Рунге и профили для теста 5."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.6))

    ax = axes[0]
    for key, color, marker, label in (
        ("test5a", C_H, "o-", "тест 5а (Гаммерштейн)"),
        ("test5b", C_U, "s-", "тест 5б (Урысон)"),
    ):
        d = data[key]["gauss"]
        h = np.asarray(d["h"], float)
        diff = np.asarray(d["diff"], float)
        m = diff > 0
        ax.loglog(h[m], diff[m], marker, color=color, mfc="none", label=label)
    _h_axis(ax, [h for key in ("test5a", "test5b") for h in data[key]["gauss"]["h"]])
    ax.set_xlabel("эффективный шаг $h$ (узлы Гаусса)")
    ax.set_ylabel(r"$\|u_h-u_{h/2}\|_\infty$")
    ax.set_title("Квадратура Гаусса--Лежандра: спектральная сходимость", fontsize=9)
    _legend(ax, loc="lower left")

    ax = axes[1]
    for key, color, label in (("N32", C_H, "$N=32$"), ("N64", C_OR, "$N=64$"),
                              ("N128", C_G, "$N=128$")):
        if key in data.get("profiles", {}):
            pr = data["profiles"][key]
            ax.plot(np.asarray(pr["x"]), np.asarray(pr["u"]), color=color, label=label)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u_h(x)$")
    ax.set_title("Тест 5а: профили решений", fontsize=9)
    _legend(ax, loc="best")
    fig.tight_layout()
    return _save(fig, path)


# ----------------------------------------------------------------------
def fig_time(data: Dict, path: str) -> str:
    """Время работы M1 и M2 в зависимости от rho."""
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    for key, color, marker, label in (
        ("hammerstein", C_H, "o", "Гаммерштейн"),
        ("urysohn", C_U, "s", "Урысон"),
    ):
        d = data[key]
        ax.semilogy(d["rho"], d["t_picard"], marker, ls="none", color=color,
                    ms=6, label=f"M1, {label}")
        ax.semilogy(d["rho"], d["t_newton"], marker, ls="none", mfc="none",
                    color=color, ms=6, label=f"M2, {label}")
    ax.set_xlabel(RHO_LABEL)
    _plain_log_axis(ax, "y")
    ax.set_ylabel("время, мс")
    ax.set_title("Время работы методов (N=64)", fontsize=9)
    _legend(ax, loc="upper left", fontsize=7)
    return _save(fig, path)
