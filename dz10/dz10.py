"""
Домашнее задание 10. СЛАУ и метод Гаусса.

Запуск:  python dz10.py
Печатает этапы метода Гаусса (без выбора и с частичным выбором ведущего
элемента), сравнение с numpy.linalg.solve и проверки det / rank / cond.
"""
import numpy as np

np.set_printoptions(precision=6, suppress=True, linewidth=110)


# ---------------------------------------------------------------------------
# Метод Гаусса
# ---------------------------------------------------------------------------
def gauss_solve(A, b, pivoting=True, verbose=True):
    """Решает Ax = b методом Гаусса.

    pivoting=True  — частичный выбор ведущего элемента (максимум |a_ik| в столбце);
    pivoting=False — ведущий элемент всегда диагональный.
    Печатает расширенную матрицу после каждого шага прямого хода.
    Возвращает (x, число перестановок строк).
    """
    M = np.hstack([np.array(A, dtype=float), np.array(b, dtype=float).reshape(-1, 1)])
    n = len(M)
    swaps = 0
    if verbose:
        print("Расширенная матрица [A | b]:")
        print(M)

    # Прямой ход
    for k in range(n - 1):
        if pivoting:
            p = k + int(np.argmax(np.abs(M[k:, k])))
            if p != k:
                M[[k, p]] = M[[p, k]]
                swaps += 1
                if verbose:
                    print(f"\nШаг {k + 1}: ведущий элемент |{M[k, k]:g}| в строке {p + 1}"
                          f" -> меняем строки {k + 1} и {p + 1}")
            elif verbose:
                print(f"\nШаг {k + 1}: ведущий элемент {M[k, k]:g} уже на диагонали")
        elif verbose:
            print(f"\nШаг {k + 1}: ведущий элемент a{k + 1}{k + 1} = {M[k, k]:g}")

        if M[k, k] == 0:
            raise ZeroDivisionError(f"нулевой ведущий элемент на шаге {k + 1}")
        for i in range(k + 1, n):
            m = M[i, k] / M[k, k]
            M[i, k:] -= m * M[k, k:]
            if verbose:
                print(f"  R{i + 1} = R{i + 1} - ({m:.6g}) * R{k + 1}")
        if verbose:
            print(M)

    # Обратный ход
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (M[i, -1] - M[i, i + 1:n] @ x[i + 1:]) / M[i, i]
    if verbose:
        print("Обратный ход: x =", x)
    return x, swaps


def check_matrix(A, name):
    A = np.array(A, dtype=float)
    det = np.linalg.det(A)
    rank = np.linalg.matrix_rank(A)
    cond = np.linalg.cond(A)
    print(f"{name}: det = {det:.6g}, rank = {rank}, cond = {cond:.4g} "
          f"-> {'невырождена' if rank == len(A) else 'ВЫРОЖДЕНА'}")
    return det, rank, cond


def diag_dominance(A):
    """Таблица |a_ii| против суммы модулей остальных элементов строки."""
    A = np.abs(np.array(A, dtype=float))
    rows = []
    for i in range(len(A)):
        off = A[i].sum() - A[i, i]
        rows.append((i + 1, A[i, i], off, A[i, i] > off))
    return rows


def header(text):
    print("\n" + "=" * 80)
    print(text)
    print("=" * 80)


# ---------------------------------------------------------------------------
# Задача 1
# ---------------------------------------------------------------------------
def task1():
    header("ЗАДАЧА 1. Система с перестановкой строк")
    A = [[2, 4, -2],
         [1, 3, 1],
         [3, 5, -3]]
    b = [2, 7, 1]
    check_matrix(A, "A")
    x_np = np.linalg.solve(A, b)

    print("\n--- Гаусс БЕЗ выбора ведущего элемента ---")
    x1, s1 = gauss_solve(A, b, pivoting=False)
    print("\n--- Гаусс С частичным выбором ведущего элемента ---")
    x2, s2 = gauss_solve(A, b, pivoting=True)

    print("\nnumpy.linalg.solve:", x_np)
    print(f"\n{'Вариант':<13} | {'Решение':<30} | {'Совпадает с NumPy':<17} | Перестановок")
    for name, x, s in [("Без pivoting", x1, s1), ("С pivoting", x2, s2)]:
        print(f"{name:<13} | {str(np.round(x, 10)):<30} | "
              f"{str(np.allclose(x, x_np, atol=1e-12)):<17} | {s}")
    print("max|x_без - x_с| =", np.max(np.abs(x1 - x2)))

    print("\nПодстановка решения (с pivoting) в уравнения:")
    A_ = np.array(A, float)
    for i in range(3):
        lhs = A_[i] @ x2
        print(f"  уравнение {i + 1}: {lhs:.12f} = {b[i]}  (невязка {lhs - b[i]:.1e})")


# ---------------------------------------------------------------------------
# Задача 2
# ---------------------------------------------------------------------------
def task2():
    header("ЗАДАЧА 2. Диагональное преобладание и его потеря")
    systems = {
        "A": ([[10, 2, 1], [1, 8, 2], [2, 1, 12]], [13, 11, 15]),
        "B": ([[1, 2, 10], [2, 8, 1], [12, 1, 2]], [13, 11, 15]),
    }
    summary = []
    for name, (A, b) in systems.items():
        print(f"\nСистема {name}: проверка диагонального преобладания по строкам")
        print(f"{'строка':>6} | {'|a_ii|':>6} | {'сумма остальных':>15} | преобладает?")
        rows = diag_dominance(A)
        for i, d, off, ok in rows:
            print(f"{i:>6} | {d:>6g} | {off:>15g} | {'да' if ok else 'НЕТ'}")
        dd = all(r[3] for r in rows)
        det, rank, cond = check_matrix(A, f"Система {name}")
        x_np = np.linalg.solve(A, b)

        print(f"\n--- Система {name}, Гаусс БЕЗ pivoting ---")
        x1, _ = gauss_solve(A, b, pivoting=False)
        print(f"\n--- Система {name}, Гаусс С pivoting ---")
        x2, s2 = gauss_solve(A, b, pivoting=True)
        e1 = np.max(np.abs(x1 - x_np))
        e2 = np.max(np.abs(x2 - x_np))
        r1 = np.max(np.abs(np.array(A, float) @ x1 - b))
        r2 = np.max(np.abs(np.array(A, float) @ x2 - b))
        print(f"\nnumpy.linalg.solve: {x_np}")
        print(f"ошибка без pivoting: {e1:.2e} (невязка {r1:.2e})")
        print(f"ошибка с pivoting:   {e2:.2e} (невязка {r2:.2e}), перестановок: {s2}")
        summary.append((name, dd, det, cond, e1, e2))

    print(f"\n{'Система':<7} | {'Диаг. преобл.':<13} | {'det A':>8} | {'cond(A)':>8} | "
          f"{'Ошибка без piv.':>15} | {'Ошибка с piv.':>13}")
    for name, dd, det, cond, e1, e2 in summary:
        print(f"{name:<7} | {'да' if dd else 'нет':<13} | {det:>8.4g} | {cond:>8.4g} | "
              f"{e1:>15.2e} | {e2:>13.2e}")

    # Модельный пример: что делает маленький ведущий элемент при потере преобладания
    print("\nДемонстрация: та же система B, но a11 = 1e-14 вместо 1")
    A = np.array([[1e-14, 2, 10], [2, 8, 1], [12, 1, 2]])
    b = np.array([13, 11, 15.0])
    x_np = np.linalg.solve(A, b)
    x1, _ = gauss_solve(A, b, pivoting=False, verbose=False)
    x2, _ = gauss_solve(A, b, pivoting=True, verbose=False)
    print(f"  ошибка без pivoting: {np.max(np.abs(x1 - x_np)):.2e}")
    print(f"  ошибка с pivoting:   {np.max(np.abs(x2 - x_np)):.2e}")


if __name__ == "__main__":
    task1()
    task2()
