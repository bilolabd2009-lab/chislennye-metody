"""
Домашнее задание 11. Итерационный метод Якоби для решения СЛАУ.

Запуск:  python dz11.py
Печатает таблицы по двум задачам, сохраняет графики
task1_n20.png, task1_n50.png, task2_residuals.png рядом со скриптом.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=110)
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Метод Якоби
# ---------------------------------------------------------------------------
def diag_dominance(A, verbose=True):
    """Проверка диагонального преобладания по строкам.

    Возвращает (строго ли для всех строк, нестрого ли для всех, таблица).
    """
    A = np.abs(np.asarray(A, dtype=float))
    rows = []
    for i in range(len(A)):
        off = A[i].sum() - A[i, i]
        rows.append((i + 1, A[i, i], off))
    strict = all(d > off for _, d, off in rows)
    weak = all(d >= off for _, d, off in rows)
    if verbose:
        print(f"{'строка':>6} | {'|a_ii|':>10} | {'сумма остальных':>15} | доминирует?")
        for i, d, off in rows:
            mark = "да (строго)" if d > off else ("равенство" if d == off else "НЕТ")
            print(f"{i:>6} | {d:>10g} | {off:>15g} | {mark}")
    return strict, weak, rows


def spectral_radius_jacobi(A):
    """rho(B_J), где B_J = -D^{-1}(L + U) — матрица итераций Якоби."""
    A = np.asarray(A, dtype=float)
    D = np.diag(A)
    B = -(A - np.diag(D)) / D[:, None]
    return max(abs(np.linalg.eigvals(B)))


def jacobi(A, b, eps=1e-8, max_iter=10_000, x0=None, check=True):
    """Метод Якоби: x_{k+1} = D^{-1} (b - (L + U) x_k).

    Стоп: ||x_{k+1} - x_k||_inf < eps. Журнал: невязка ||b - A x_k||_inf и шаг на
    каждой итерации. Перед запуском проверяет диагональное преобладание
    (только предупреждает — по условию метод всё равно запускаем).
    Возвращает (x, итераций, статус, журнал невязок, журнал шагов).
    """
    A = np.asarray(A, dtype=float)
    b = np.asarray(b, dtype=float)
    if check:
        strict, weak, _ = diag_dominance(A, verbose=False)
        if not strict:
            print("  предупреждение: строгого диагонального преобладания нет"
                  + (" (есть нестрогое)" if weak else ""))
    D = np.diag(A)
    R = A - np.diag(D)
    x = np.zeros_like(b) if x0 is None else np.asarray(x0, dtype=float).copy()
    residuals, steps = [], []
    for k in range(1, max_iter + 1):
        x_new = (b - R @ x) / D
        step = np.max(np.abs(x_new - x))
        x = x_new
        residuals.append(np.max(np.abs(b - A @ x)))
        steps.append(step)
        if not np.isfinite(step):
            return x, k, "расходится (переполнение)", residuals, steps
        if step < eps:
            return x, k, "сошёлся", residuals, steps
    return x, max_iter, "не сошёлся за max_iter", residuals, steps


def print_jacobi_log(residuals, steps, head=8, tail=4):
    """Журнал итераций: невязка и шаг (первые head и последние tail строк)."""
    n = len(residuals)
    idx = list(range(n)) if n <= head + tail else list(range(head)) + [None] + list(range(n - tail, n))
    print(f"  {'k':>6} | {'невязка ||b-Ax||':>17} | {'шаг ||x_k+1 - x_k||':>19}")
    for i in idx:
        if i is None:
            print(f"  {'...':>6} | {'...':>17} | {'...':>19}")
        else:
            print(f"  {i + 1:>6} | {residuals[i]:>17.4e} | {steps[i]:>19.4e}")


def header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Задача 1. Уравнение Пуассона -u'' = 1, u(0) = u(1) = 0
# ---------------------------------------------------------------------------
def poisson_system(n):
    h = 1 / (n + 1)
    A = (np.diag(np.full(n, 2.0)) + np.diag(np.full(n - 1, -1.0), 1)
         + np.diag(np.full(n - 1, -1.0), -1)) / h**2
    b = np.ones(n)
    x = h * np.arange(1, n + 1)
    return A, b, x


def task1():
    header("ЗАДАЧА 1. Уравнение Пуассона -u'' = 1 на (0, 1), u(0) = u(1) = 0")
    eps = 1e-8
    table = []
    for n in (20, 50):
        A, b, x = poisson_system(n)
        u_exact = x * (1 - x) / 2
        print(f"\nn = {n}, h = 1/{n + 1}")
        tri = np.allclose(A, np.triu(np.tril(A, 1), -1))
        print(f"трёхдиагональная: {tri}")
        if n == 20:
            strict, weak, _ = diag_dominance(A)
        else:
            strict, weak, _ = diag_dominance(A, verbose=False)
        print(f"строгое преобладание во всех строках: {strict}; нестрогое: {weak}")
        rho = spectral_radius_jacobi(A)
        print(f"rho(B_J) = {rho:.6f}  (теория cos(pi*h) = {np.cos(np.pi / (n + 1)):.6f})")

        u, it, status, res, steps = jacobi(A, b, eps=eps, max_iter=100_000, check=False)
        err = np.max(np.abs(u - u_exact))
        print(f"Якоби: {it} итераций, статус: {status}")
        print_jacobi_log(res, steps)
        print(f"max|u_i - u_точн(x_i)| = {err:.3e}")
        table.append((n, it, err, rho))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        xx = np.linspace(0, 1, 300)
        ax1.plot(xx, xx * (1 - xx) / 2, label="точное u(x) = x(1−x)/2")
        ax1.plot(x, u, "o", ms=4, label="Якоби в узлах")
        ax1.set_title(f"(а) решение, n = {n}")
        ax1.set_xlabel("x")
        ax1.legend()
        ax1.grid(alpha=0.3)
        ax2.semilogy(range(1, len(res) + 1), res, label="невязка ‖b − Au‖∞")
        ax2.semilogy(range(1, len(steps) + 1), steps, label="шаг ‖u_{k+1} − u_k‖∞")
        ax2.axhline(eps, color="gray", ls="--", lw=0.8, label="ε = 1e−8")
        ax2.set_title(f"(б) сходимость Якоби, n = {n}: {it} итераций")
        ax2.set_xlabel("итерация")
        ax2.legend()
        ax2.grid(alpha=0.3, which="both")
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, f"task1_n{n}.png"), dpi=120)
        plt.close(fig)

    print(f"\n{'n':>3} | {'итераций':>8} | {'макс. ошибка':>12} | rho(B_J)")
    for n, it, err, rho in table:
        print(f"{n:>3} | {it:>8} | {err:>12.3e} | {rho:.6f}")
    print(f"Отношение итераций n=50 / n=20: {table[1][1] / table[0][1]:.2f}, "
          f"теория ((51/21)^2 = {(51 / 21) ** 2:.2f})")


# ---------------------------------------------------------------------------
# Задача 2. Перестановка строк и начальное приближение
# ---------------------------------------------------------------------------
def task2():
    header("ЗАДАЧА 2. Система 4x4: доминирование, перестановка строк, x0")
    A = np.array([[1, 2, -3, 1],
                  [4, -1, 1, 2],
                  [2, 3, 1, -1],
                  [1, -2, 3, 5]], dtype=float)
    b = np.array([5, 0, 10, 3], dtype=float)
    x_true = np.linalg.solve(A, b)
    print("Точное решение (numpy.linalg.solve):", x_true)

    print("\n1) Доминирование ДО перестановки:")
    diag_dominance(A)
    print(f"rho(B_J) = {spectral_radius_jacobi(A):.4f}")

    print("\n2) Эксперимент 1: как есть, x0 = 0, eps = 1e-10, max_iter = 500")
    x1, it1, st1, res1, stp1 = jacobi(A, b, eps=1e-10, max_iter=500)
    print_jacobi_log(res1, stp1, head=6, tail=3)
    print(f"  статус: {st1}, итераций: {it1}, последняя невязка: {res1[-1]:.3e}")

    print("\n3) Эксперимент 2: меняем строки 1<->2 и 3<->4 (вместе с b)")
    perm = [1, 0, 3, 2]
    A2, b2 = A[perm], b[perm]
    print(A2, "\nb =", b2)
    print("Доминирование ПОСЛЕ перестановки:")
    strict2, _, _ = diag_dominance(A2)
    rho2 = spectral_radius_jacobi(A2)
    print(f"rho(B_J) = {rho2:.4f}")
    x2, it2, st2, res2, stp2 = jacobi(A2, b2, eps=1e-10, max_iter=500)
    print_jacobi_log(res2, stp2, head=6, tail=3)
    print(f"  статус: {st2}, итераций: {it2}, последняя невязка: {res2[-1]:.3e}")

    # Поиск перестановки строк с наименьшим rho(B_J) (для объяснения)
    from itertools import permutations
    best = min(permutations(range(4)),
               key=lambda p: spectral_radius_jacobi(A[list(p)])
               if np.all(A[list(p)].diagonal() != 0) else np.inf)
    rho_best = spectral_radius_jacobi(A[list(best)])
    print(f"\nЛучшая из 24 перестановок строк: {[i + 1 for i in best]}, rho(B_J) = {rho_best:.4f}")
    print("Строгое преобладание достижимо хоть при какой-то перестановке:",
          any(diag_dominance(A[list(p)], verbose=False)[0] for p in permutations(range(4))))

    print("\nЭксперимент 2б: перестановка, которая реально работает")
    A3, b3 = A[list(best)], b[list(best)]
    print(A3, "\nb =", b3)
    diag_dominance(A3)
    print(f"rho(B_J) = {rho_best:.4f}")
    x3, it3, st3, res3, stp3 = jacobi(A3, b3, eps=1e-10, max_iter=500)
    print_jacobi_log(res3, stp3, head=8, tail=4)
    print(f"  статус: {st3}, итераций: {it3}, max|x - x*| = {np.max(np.abs(x3 - x_true)):.2e}")

    print("\n4) Эксперимент 3: разные x0")
    x0s = {"нули": np.zeros(4), "единицы": np.ones(4),
           "случайный": np.random.default_rng(0).normal(size=4)}
    print(f"{'x0':<10} | {'перест. 1<->2, 3<->4':>22} | {'перест. ' + str([i + 1 for i in best]):>22}")
    for name, x0 in x0s.items():
        _, ita, sta, _, _ = jacobi(A2, b2, eps=1e-10, max_iter=500, x0=x0, check=False)
        _, itb, stb, _, _ = jacobi(A3, b3, eps=1e-10, max_iter=500, x0=x0, check=False)
        print(f"{name:<10} | {str(ita) + ' (' + sta.split()[0] + ')':>22} | "
              f"{str(itb) + ' (' + stb.split()[0] + ')':>22}")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    # после переполнения — inf/nan; значения около 1e308 matplotlib в лог-шкале не рисует
    fin1 = [r for r in res1 if np.isfinite(r) and r < 1e300]
    axes[0].plot(range(1, len(fin1) + 1), np.log10(fin1))
    axes[0].set_title(f"Эксп. 1: как есть — расходится\n(переполнение на итерации {it1})")
    axes[1].semilogy(range(1, len(res2) + 1), res2, color="C1")
    axes[1].set_title(f"Эксп. 2: строки 1↔2, 3↔4\n{st2}")
    axes[2].semilogy(range(1, len(res3) + 1), res3, color="C2")
    axes[2].set_title(f"Эксп. 2б: порядок строк {[i + 1 for i in best]}\n{st3}, {it3} итераций")
    for ax in axes:
        ax.set_xlabel("итерация")
        ax.set_ylabel("невязка ‖b − Ax‖∞")
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("lg ‖b − Ax‖∞")
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "task2_residuals.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    task1()
    task2()
