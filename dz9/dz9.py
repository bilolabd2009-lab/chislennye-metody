"""
Домашнее задание 9. Метод Ньютона и метод секущих.

Запуск:  python dz9.py
Печатает журналы и таблицы по трём задачам, сохраняет графики
task1_plot.png и task2_plot.png рядом со скриптом.
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Методы
# ---------------------------------------------------------------------------
def bisection(f, a, b, eps=1e-10, max_iter=200):
    """Бисекция. Стоп: длина интервала < eps. Возвращает (корень, итераций, журнал)."""
    fa = f(a)
    if fa * f(b) > 0:
        raise ValueError("на концах нет смены знака")
    log = []
    k = 0
    while (b - a) >= eps and k < max_iter:
        k += 1
        c = (a + b) / 2
        fc = f(c)
        log.append((k, a, b, c, fc))
        if fc == 0:
            a = b = c
        elif fa * fc < 0:
            b = c
        else:
            a, fa = c, fc
    return (a + b) / 2, k, log


def newton(f, df, x0, eps=1e-10, max_iter=50):
    """Метод Ньютона: x_{k+1} = x_k - f(x_k) / f'(x_k).

    Стоп: |x_{k+1} - x_k| < eps. Возвращает (корень, итераций, статус, журнал).
    Журнал: (k, x_k, f(x_k), f'(x_k), шаг = x_{k+1} - x_k).
    """
    x = x0
    log = []
    for k in range(1, max_iter + 1):
        fx, dfx = f(x), df(x)
        if dfx == 0:
            log.append((k, x, fx, dfx, float("nan")))
            return x, k, "f'(x)=0", log
        step = -fx / dfx
        log.append((k, x, fx, dfx, step))
        x = x + step
        if abs(step) < eps:
            return x, k, "сошёлся", log
    return x, max_iter, "не сошёлся", log


def secant(f, x0, x1, eps=1e-10, max_iter=50):
    """Метод секущих: x_{k+1} = x_k - f(x_k) (x_k - x_{k-1}) / (f(x_k) - f(x_{k-1})).

    Стоп: |x_{k+1} - x_k| < eps. Журнал: (k, x_{k-1}, x_k, f(x_k), шаг).
    """
    f0, f1 = f(x0), f(x1)
    log = []
    for k in range(1, max_iter + 1):
        if f1 == f0:
            return x1, k, "деление на 0", log
        step = -f1 * (x1 - x0) / (f1 - f0)
        log.append((k, x0, x1, f1, step))
        x0, f0 = x1, f1
        x1 = x1 + step
        f1 = f(x1)
        if abs(step) < eps:
            return x1, k, "сошёлся", log
    return x1, max_iter, "не сошёлся", log


# ---------------------------------------------------------------------------
# Печать
# ---------------------------------------------------------------------------
def print_newton_log(log):
    print(f"{'k':>3} | {'x_k':>20} | {'f(x_k)':>12} | {'f`(x_k)':>12} | {'шаг':>12}")
    for k, x, fx, dfx, st in log:
        print(f"{k:>3} | {x:>20.15f} | {fx:>12.4e} | {dfx:>12.4e} | {st:>12.4e}")


def print_bisection_log(log):
    print(f"{'k':>3} | {'a':>16} | {'b':>16} | {'c':>16} | {'f(c)':>12} | {'b-a':>10}")
    for k, a, b, c, fc in log:
        print(f"{k:>3} | {a:>16.12f} | {b:>16.12f} | {c:>16.12f} | {fc:>12.4e} | {b - a:>10.3e}")


def print_secant_log(log):
    print(f"{'k':>3} | {'x_(k-1)':>20} | {'x_k':>20} | {'f(x_k)':>12} | {'шаг':>12}")
    for k, xp, x, fx, st in log:
        print(f"{k:>3} | {xp:>20.15f} | {x:>20.15f} | {fx:>12.4e} | {st:>12.4e}")


def header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


def plot_function(f, a, b, title, filename, roots=()):
    xs = [a + (b - a) * i / 600 for i in range(601)]
    plt.figure(figsize=(7, 4))
    plt.plot(xs, [f(x) for x in xs], label=title)
    plt.axhline(0, color="black", linewidth=0.8)
    if roots:
        plt.scatter(roots, [0] * len(roots), color="red", zorder=3, label="корень")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, filename), dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# Задача 1
# ---------------------------------------------------------------------------
def task1():
    header("ЗАДАЧА 1. f(x) = x^3 - 2x - 5, eps = 1e-10")
    f = lambda x: x**3 - 2 * x - 5
    df = lambda x: 3 * x**2 - 2
    a, b, eps = 2.0, 3.0, 1e-10
    print(f"f(2) = {f(a)}, f(3) = {f(b)} -> смена знака, корень на [2, 3]")

    rb, nb, logb = bisection(f, a, b, eps)
    rn, nn, sn, logn = newton(f, df, a, eps)
    rs, ns, ss, logs = secant(f, a, b, eps)
    plot_function(f, -1, 3, "f(x) = x³ − 2x − 5", "task1_plot.png", [rn])

    print("\nЖурнал Ньютона (x0 = 2):")
    print_newton_log(logn)
    print("\nЖурнал секущих (x0 = 2, x1 = 3):")
    print_secant_log(logs)
    print("\nЖурнал бисекции на [2, 3]:")
    print_bisection_log(logb)

    print(f"\n{'Метод':<10} | {'Корень':>18} | Итераций")
    for name, r, n in [("Бисекция", rb, nb), ("Секущие", rs, ns), ("Ньютон", rn, nn)]:
        print(f"{name:<10} | {r:>18.12f} | {n}")
    print(f"\nНьютон быстрее бисекции в {nb / nn:.1f} раза по числу итераций")
    print(f"|бисекция - Ньютон| = {abs(rb - rn):.2e}, |секущие - Ньютон| = {abs(rs - rn):.2e}")


# ---------------------------------------------------------------------------
# Задача 2
# ---------------------------------------------------------------------------
def task2():
    header("ЗАДАЧА 2. f(x) = x^3 - 2x + 2, плохой старт")
    f = lambda x: x**3 - 2 * x + 2
    df = lambda x: 3 * x**2 - 2
    eps = 1e-10

    # единственность корня: f' = 0 при x = ±sqrt(2/3); оба экстремума выше нуля
    xm = math.sqrt(2 / 3)
    print(f"Экстремумы: f({-xm:.4f}) = {f(-xm):.4f} (max), f({xm:.4f}) = {f(xm):.4f} (min) > 0")
    print("-> правее локального максимума функция положительна, корень один (левее -0.816)")

    r0, n0, s0, log0 = newton(f, df, 0.0, eps, max_iter=20)
    print("\nНьютон, x0 = 0 (первые 6 шагов из 20):")
    print_newton_log(log0[:6])
    print(f"... статус после 20 итераций: {s0}, x = {r0}")

    r2, n2, s2, log2 = newton(f, df, -2.0, eps)
    print("\nНьютон, x0 = -2:")
    print_newton_log(log2)

    rs, ns, ss, logs = secant(f, -2.0, -1.0, eps)
    print("\nСекущие, x0 = -2, x1 = -1:")
    print_secant_log(logs)

    rb, nb, logb = bisection(f, -2.0, -1.0, eps)
    print("\nБисекция на [-2, -1] (первые 5 и последние 3 шага из", nb, "):")
    print_bisection_log(logb[:5])
    print("  ...")
    print_bisection_log(logb[-3:])
    plot_function(f, -3, 3, "f(x) = x³ − 2x + 2", "task2_plot.png", [r2])

    print(f"\n{'Метод':<9} | {'Старт':<9} | {'Корень':>18} | Итераций")
    rows = [("Ньютон", "0", "нет (цикл 0↔1)", f">{n0}"),
            ("Ньютон", "-2", f"{r2:.12f}", n2),
            ("Секущие", "-2, -1", f"{rs:.12f}", ns),
            ("Бисекция", "[-2, -1]", f"{rb:.12f}", nb)]
    for m, st, r, n in rows:
        print(f"{m:<9} | {st:<9} | {r:>18} | {n}")


# ---------------------------------------------------------------------------
# Задача 3
# ---------------------------------------------------------------------------
def task3():
    header("ЗАДАЧА 3. f(x) = cos x - kx")
    eps = 1e-10

    k = 0.5
    f = lambda x: math.cos(x) - k * x
    df = lambda x: -math.sin(x) - k
    print(f"k = 0.5: f(0) = {f(0):.4f} > 0, f(2) = {f(2):.4f} < 0 -> корень на [0, 2]")
    rb, nb, _ = bisection(f, 0.0, 2.0, eps)
    rn, nn, _, _ = newton(f, df, 0.0, eps)
    rs, ns, _, _ = secant(f, 0.0, 2.0, eps)
    print(f"\n{'Метод':<10} | {'Корень':>18} | Итераций")
    for name, r, n in [("Бисекция", rb, nb), ("Секущие", rs, ns), ("Ньютон", rn, nn)]:
        print(f"{name:<10} | {r:>18.12f} | {n}")

    print(f"\n{'k':>4} | {'Корень':>18} | Итераций Ньютона (x0 = 0)")
    for k in (0.5, 1, 2, 5):
        f = lambda x, k=k: math.cos(x) - k * x
        df = lambda x, k=k: -math.sin(x) - k
        r, n, s, _ = newton(f, df, 0.0, eps)
        print(f"{k:>4} | {r:>18.12f} | {n}")

    # точность: эталон — корень, найденный с eps = 1e-15
    k = 0.5
    f = lambda x: math.cos(x) - k * x
    df = lambda x: -math.sin(x) - k
    ref, _, _, _ = newton(f, df, 0.0, 1e-15)
    print(f"\nk = 0.5, эталонный корень {ref:.16f}")
    print(f"{'eps':>6} | {'Итераций':>8} | {'Фактическая ошибка':>18} | последний шаг")
    for e in (1e-4, 1e-8, 1e-12):
        r, n, s, log = newton(f, df, 0.0, e)
        print(f"{e:>6.0e} | {n:>8} | {abs(r - ref):>18.2e} | {abs(log[-1][4]):.2e}")
    print("Ошибка по шагам Ньютона (k = 0.5, x0 = 0):")
    _, _, _, log = newton(f, df, 0.0, 1e-15)
    for k_, x, *_ in log:
        print(f"  k = {k_}: |x_k - x*| = {abs(x - ref):.2e}")


if __name__ == "__main__":
    task1()
    task2()
    task3()
