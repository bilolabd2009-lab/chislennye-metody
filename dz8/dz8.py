"""
Домашнее задание 8. Локализация корня и метод половинного деления.

Запуск:  python dz8.py
Печатает таблицы по всем трём задачам и сохраняет графики
task2_plot.png и task3_plot.png рядом со скриптом.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Метод половинного деления
# ---------------------------------------------------------------------------
def bisection(f, a, b, eps=1e-6, max_iter=200):
    """Ищет корень f на [a, b] методом бисекции.

    Останавливается, когда длина интервала b - a < eps
    (или когда f(c) == 0 точно, или исчерпан max_iter).
    Возвращает (корень, журнал). Журнал: список словарей
    {k, a, b, c, fc, length}, где a, b — интервал на шаге k,
    length — длина интервала ПОСЛЕ шага k.
    """
    fa, fb = f(a), f(b)
    if fa == 0:
        return a, []
    if fb == 0:
        return b, []
    if fa * fb > 0:
        raise ValueError(f"На [{a}, {b}] нет смены знака: f(a)={fa}, f(b)={fb}")

    log = []
    k = 0
    while (b - a) >= eps and k < max_iter:
        k += 1
        c = (a + b) / 2
        fc = f(c)
        row = {"k": k, "a": a, "b": b, "c": c, "fc": fc}
        if fc == 0:                 # попали точно в корень
            a = b = c
        elif fa * fc < 0:           # корень в левой половине
            b, fb = c, fc
        else:                       # корень в правой половине
            a, fa = c, fc
        row["length"] = b - a
        log.append(row)
    root = (a + b) / 2
    return root, log


def print_log(log):
    print(f"{'k':>3} | {'a':>12} | {'b':>12} | {'c':>12} | {'f(c)':>13} | {'b-a':>10}")
    print("-" * 78)
    for r in log:
        print(f"{r['k']:>3} | {r['a']:>12.8f} | {r['b']:>12.8f} | {r['c']:>12.8f} | "
              f"{r['fc']:>13.4e} | {r['length']:>10.3e}")


def theory_n(delta0, eps):
    """Теоретическое число шагов: наименьшее n с delta0 / 2^n < eps."""
    return math.ceil(math.log2(delta0 / eps))


# ---------------------------------------------------------------------------
# Задача 1
# ---------------------------------------------------------------------------
def task1():
    print("=" * 78)
    print("ЗАДАЧА 1. f(x) = x^3 - 2x - 5 на [2, 3]")
    f = lambda x: x**3 - 2 * x - 5
    a, b, eps = 2.0, 3.0, 1e-6
    print(f"f(2) = {f(a)},  f(3) = {f(b)}  -> знаки разные, корень есть")

    root, log = bisection(f, a, b, eps)
    print_log(log)

    first_small = next(r["k"] for r in log if r["length"] < eps)
    print(f"\nКорень: x = {root:.8f}")
    print(f"|f(x)| = {abs(f(root)):.3e}  (< 1e-6: {abs(f(root)) < 1e-6})")
    print(f"Длина интервала впервые < 1e-6 на итерации {first_small}")
    print(f"Теория: log2(1 / 1e-6) = {math.log2((b - a) / eps):.3f} -> "
          f"n = {theory_n(b - a, eps)}")
    return root, first_small


# ---------------------------------------------------------------------------
# Задача 2
# ---------------------------------------------------------------------------
def task2():
    print("\n" + "=" * 78)
    print("ЗАДАЧА 2. f(x) = x^3 - 4x на [-3, 3]")
    f = lambda x: x**3 - 4 * x

    # 1. Таблица значений с шагом 0.5 и график
    xs = [-3 + 0.5 * i for i in range(13)]
    print("\nТаблица значений:")
    print("   x  : " + " ".join(f"{x:6.1f}" for x in xs))
    print(" f(x) : " + " ".join(f"{f(x):6.2f}" for x in xs))

    grid = [-3 + 6 * i / 600 for i in range(601)]
    plt.figure(figsize=(7, 4))
    plt.plot(grid, [f(x) for x in grid], label="f(x) = x³ − 4x")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.scatter([-2, 0, 2], [0, 0, 0], color="red", zorder=3, label="корни")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.title("Задача 2: график f(x) на [−3, 3]")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "task2_plot.png"), dpi=120)
    plt.close()

    # 2. Локализация. Интервалы из таблицы с шагом 0.5, на концах f != 0.
    # (Симметричные интервалы вроде [-3, -1] дают корень ровно в середине,
    #  и бисекция заканчивается за 1 шаг — для демонстрации метода это неинтересно.)
    intervals = [(-3.0, -1.5), (-1.0, 0.5), (1.5, 3.0)]
    exact = [-2.0, 0.0, 2.0]
    eps = 1e-8

    print("\nПроверка смены знака:")
    for (a, b) in intervals:
        print(f"  [{a:5.1f}, {b:4.1f}]: f(a) = {f(a):8.3f}, f(b) = {f(b):8.3f}")

    print(f"\n{'интервал':>14} | {'корень (числ.)':>16} | {'аналит.':>7} | "
          f"{'|Δ|':>10} | итераций")
    print("-" * 70)
    rows = []
    for (a, b), ex in zip(intervals, exact):
        root, log = bisection(f, a, b, eps)
        d = abs(root - ex)
        rows.append(((a, b), root, ex, d, len(log)))
        print(f"[{a:5.1f}, {b:4.1f}] | {root:16.10f} | {ex:7.1f} | {d:10.2e} | {len(log):>8}")
    print(f"Теория для Δ0 = 1.5: n = {theory_n(1.5, eps)}")

    # Интервалы по подсказке (целые точки -3..3): f(-2)=f(0)=f(2)=0, поэтому
    # берём соседние целые точки по обе стороны от корня.
    print("\nПо подсказке (целые концы):")
    for (a, b) in [(-3.0, -1.0), (-1.0, 1.0), (1.0, 3.0)]:
        root, log = bisection(f, a, b, eps)
        print(f"  [{a:4.0f}, {b:3.0f}]: f(a) = {f(a):6.1f}, f(b) = {f(b):6.1f} -> "
              f"корень {root:g} за {len(log)} итерацию (середина отрезка — ровно корень)")

    # 3. Бисекция на всём [-3, 3] без локализации
    root, log = bisection(f, -3.0, 3.0, eps)
    print(f"\nБисекция на [-3, 3] целиком: корень = {root}, итераций = {len(log)}")
    print("  (первая же середина c = 0 даёт f(0) = 0 — найден только корень 0)")

    # Для сравнения: несимметричный интервал без локализации
    root2, log2 = bisection(f, -3.0, 2.5, eps)
    print(f"Для сравнения [-3, 2.5]: корень = {root2:.10f}, итераций = {len(log2)}")
    return rows


# ---------------------------------------------------------------------------
# Задача 3
# ---------------------------------------------------------------------------
def task3():
    print("\n" + "=" * 78)
    print("ЗАДАЧА 3. f(x) = e^x - 3x на [0, 1]")
    f = lambda x: math.exp(x) - 3 * x
    a, b = 0.0, 1.0
    print(f"f(0) = {f(a):.4f} > 0,  f(1) = {f(b):.4f} < 0  -> смена знака есть")

    epss = [1e-2, 1e-4, 1e-6, 1e-8, 1e-10]
    print(f"\n{'eps':>8} | {'итераций':>8} | {'теория':>6} | {'длина интервала':>15} | "
          f"{'|f(корень)|':>11} | корень")
    print("-" * 80)
    rows = []
    for eps in epss:
        root, log = bisection(f, a, b, eps)
        n = len(log)
        length = log[-1]["length"]
        rows.append((eps, n, theory_n(b - a, eps), length, abs(f(root)), root))
        print(f"{eps:>8.0e} | {n:>8} | {theory_n(b - a, eps):>6} | {length:>15.3e} | "
              f"{abs(f(root)):>11.3e} | {root:.12f}")

    ns = [r[1] for r in rows]
    print("\nПрирост итераций на каждые 2 порядка точности:",
          [ns[i + 1] - ns[i] for i in range(len(ns) - 1)],
          f"(теория: log2(100) = {math.log2(100):.2f})")

    plt.figure(figsize=(7, 4))
    plt.semilogx(epss, ns, "o-", label="фактически")
    plt.semilogx(epss, [math.log2(1 / e) for e in epss], "--",
                 label="log₂(Δ₀/ε)")
    plt.gca().invert_xaxis()
    plt.grid(alpha=0.3, which="both")
    plt.xlabel("ε (лог. шкала)")
    plt.ylabel("число итераций")
    plt.title("Задача 3: число итераций бисекции от точности")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "task3_plot.png"), dpi=120)
    plt.close()
    return rows


if __name__ == "__main__":
    task1()
    task2()
    task3()
