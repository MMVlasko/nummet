#!/usr/bin/env python3
"""Извлечение фрагментов кода в отдельные файлы для приложения отчёта.

Листинги в отчёте должны быть короткими, поэтому из модулей вырезаются
только ключевые функции (по именам, при необходимости --- ``Класс.метод``).
Полные исходники входят в архив репозитория.

Запуск::

    python scripts/extract_listings.py --out ../report/listings
"""

from __future__ import annotations

import argparse
import ast
import os
import textwrap

# (файл, [квалифицированные имена функций], имя листинга)
PLAN = [
    ("feq/quadratures.py", ["trapezoid"], "01_trapezoid.py"),
    ("feq/quadratures.py", ["gauss_legendre"], "02_gauss.py"),
    ("feq/equations.py",
     ["_g_hammer", "_dg_hammer", "_ury_kernel", "_ury_kernel_u"], "03_kernels.py"),
    ("feq/nystrom.py",
     ["NystromSystem.A", "NystromSystem.A_u", "NystromSystem.jacobian"],
     "04_jacobian.py"),
    ("feq/nystrom.py", ["NystromSystem.build"], "05_build.py"),
    ("feq/solvers.py", ["picard"], "06_picard.py"),
    ("feq/solvers.py", ["newton"], "07_newton.py"),
    ("tests/test_solvers.py",
     ["test_jacobian_matches_finite_differences_random"], "08_test_jac.py"),
]


def _find(tree: ast.AST, qualname: str):
    """Найти узел функции по квалифицированному имени ``Класс.метод``."""
    parts = qualname.split(".")
    node = tree
    for part in parts:
        found = None
        for child in getattr(node, "body", []):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef,
                                  ast.ClassDef)) and child.name == part:
                found = child
                break
        if found is None:
            return None
        node = found
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    return node


def extract(path: str, qualname: str):
    """Вернуть текст функции ``qualname`` (с декораторами) из файла ``path``."""
    with open(path, encoding="utf-8") as fh:
        source = fh.read()
    node = _find(ast.parse(source), qualname)
    if node is None:
        return None
    start = node.lineno
    if node.decorator_list:
        start = min(d.lineno for d in node.decorator_list)
    text = "\n".join(source.splitlines()[start - 1: node.end_lineno])
    return textwrap.dedent(text).rstrip() + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="extract code listings")
    ap.add_argument("--out", default="../report/listings")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    ok = 0
    for src, qualnames, fname in PLAN:
        parts = [extract(src, q) for q in qualnames]
        missing = [q for q, t in zip(qualnames, parts) if t is None]
        if missing:
            print(f"!! не найдено в {src}: {missing}")
            continue
        text = "\n\n".join(t.rstrip() + "\n" for t in parts)
        dst = os.path.join(args.out, fname)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"записано: {dst}  ({len(text.splitlines())} строк)")
        ok += 1
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
