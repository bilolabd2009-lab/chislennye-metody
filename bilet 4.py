import numpy as np

def gauss_solve(A, b, verbose=True, eps=1e-12, pivoting=True):
    A = [row[:] for row in A]
    b = b[:]
    n = len(A)

    def print_augmented(A, b, title=""):
        if not verbose: return
        if title: print(f"\n{title}")
        for i in range(n):
            row = " ".join(f"{A[i][j]:9.4f}" for j in range(n))
            print(f"[ {row} | {b[i]:9.4f} ]")

    print_augmented(A, b, "Исходная расширенная матрица [A | b]")

    for k in range(n):
        if pivoting:
            pivot = max(range(k, n), key=lambda i: abs(A[i][k]))
            if abs(A[pivot][k]) < eps:
                raise ValueError("Матрица вырождена или близка к вырожденной")
            if pivot != k:
                A[k], A[pivot] = A[pivot], A[k]
                b[k], b[pivot] = b[pivot], b[k]
                if verbose:
                    print(f"\nШаг {k + 1}: меняем строки {k + 1} и {pivot + 1}")
                    print_augmented(A, b)
        else:
            if abs(A[k][k]) < eps:
                raise ValueError("Нулевой ведущий элемент. Требуется pivoting.")

        for i in range(k + 1, n):
            factor = A[i][k] / A[k][k]
            if abs(factor) < eps:
                continue
            for j in range(k, n):
                A[i][j] -= factor * A[k][j]
            b[i] -= factor * b[k]
            if verbose:
                print(f"\nШаг {k + 1}: R{i + 1} = R{i + 1} − ({factor:.4f}) · R{k + 1}")
                print_augmented(A, b)

    # Обратный ход
    x = [0.0] * n
    if verbose:
        print("\nОбратная подстановка:")
    for i in range(n - 1, -1, -1):
        s = sum(A[i][j] * x[j] for j in range(i + 1, n))
        x[i] = (b[i] - s) / A[i][i]
        if verbose:
            print(f"x{i + 1} = ({b[i]:.4f} − {s:.4f}) / {A[i][i]:.4f} = {x[i]:.4f}")
    return np.array(x)
