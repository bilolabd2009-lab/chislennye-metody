import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import lagrange as scipy_lagrange


def linear_interp(x_nodes, y_nodes, x):
    for i in range(len(x_nodes) - 1):
        if x_nodes[i] <= x <= x_nodes[i + 1]:
            t = (x - x_nodes[i]) / (x_nodes[i + 1] - x_nodes[i])
            return y_nodes[i] + t * (y_nodes[i + 1] - y_nodes[i])
    raise ValueError(f"x={x} вне диапазона [{x_nodes[0]}, {x_nodes[-1]}]")


def lagrange(x_nodes, y_nodes, x):
    n = len(x_nodes)
    result = 0.0
    for i in range(n):
        L_i = 1.0
        for j in range(n):
            if i != j:
                L_i *= (x - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
        result += y_nodes[i] * L_i
    return result


def check(x_nodes, y_nodes, points):
    """Сверка своих функций с numpy.interp и scipy.interpolate.lagrange."""
    lin = [linear_interp(x_nodes, y_nodes, p) for p in points]
    lag = [lagrange(x_nodes, y_nodes, p) for p in points]
    ok_lin = np.allclose(lin, np.interp(points, x_nodes, y_nodes))
    ok_lag = np.allclose(lag, scipy_lagrange(x_nodes, y_nodes)(points), atol=1e-6)
    print(f"Совпадает с numpy.interp: {ok_lin}, с scipy.lagrange: {ok_lag}")


def print_table(name, f, x_nodes, y_nodes, points):
    print(f"{'x':>6}{name:>11}{'Линейная':>11}{'Ошибка':>11}{'Лагранж':>11}{'Ошибка':>11}")
    for p in points:
        lin, lag = linear_interp(x_nodes, y_nodes, p), lagrange(x_nodes, y_nodes, p)
        print(f"{p:>6.2f}{f(p):>11.6f}{lin:>11.6f}{abs(lin - f(p)):>11.2e}{lag:>11.6f}{abs(lag - f(p)):>11.2e}")


# ===== Задача 1 =====
print("Задача 1. Таблица значений e^x")
x = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
y = np.array([1.000, 1.649, 2.718, 4.482, 7.389, 12.182, 20.086])
points = np.array([0.25, 0.75, 1.25, 1.75, 2.25, 2.75])

print_table("e^x", np.exp, x, y, points)
check(x, y, points)

err_lin = np.array([abs(linear_interp(x, y, p) - np.exp(p)) for p in points])
err_lag = np.array([abs(lagrange(x, y, p) - np.exp(p)) for p in points])
print("Лагранж точнее в", np.round(err_lin / err_lag), "раз")
print("Оценка h²/8·e^x:  ", np.round(0.5 ** 2 / 8 * np.exp(points), 4))
print("Ошибка линейной:  ", np.round(err_lin, 4))

# проверка порядка O(h²): уменьшаем шаг вдвое, ошибка должна упасть примерно в 4 раза
xs = np.linspace(0, 3, 601)
max_err = []
for h in (0.5, 0.25, 0.125):
    nodes = np.linspace(0, 3, round(3 / h) + 1)
    max_err.append(max(abs(linear_interp(nodes, np.exp(nodes), p) - np.exp(p)) for p in xs))
    print(f"h = {h:<6} max ошибка = {max_err[-1]:.4f}")
print(f"Отношения: {max_err[0] / max_err[1]:.2f}, {max_err[1] / max_err[2]:.2f}")

plt.figure(figsize=(9, 5))
plt.plot(xs, np.exp(xs), "k--", label="$e^x$ (истина)")
plt.plot(xs, [linear_interp(x, y, p) for p in xs], "b", label="линейная")
plt.plot(xs, [lagrange(x, y, p) for p in xs], "r", alpha=.6, label="Лагранж")
plt.plot(x, y, "ko", label="узлы")
plt.title("Задача 1. Интерполяция $e^x$"); plt.xlabel("x"); plt.ylabel("y")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("task1_plot.png")

# Вывод 1: точнее полином Лагранжа: ошибка 5e-5…7e-4 против 0.04…0.49 у линейной, то есть
# меньше примерно в 100–2150 раз (в зависимости от точки). Функция e^x гладкая, узлов мало (7),
# поэтому один многочлен хорошо повторяет её кривизну. Ошибка линейной совпадает с оценкой h²/8·e^x,
# а при уменьшении шага вдвое падает почти в 4 раза, это и есть порядок O(h²).

# ===== Задача 2 =====
print("\nЗадача 2. Функция |x|")
x = np.linspace(-2, 2, 9)
y = np.abs(x)
points = np.array([-1.75, -0.75, -0.25, 0.25, 0.75, 1.75])

print_table("|x|", abs, x, y, points)
check(x, y, points)

xs = np.linspace(-2, 2, 401)
plt.figure(figsize=(9, 5))
plt.plot(xs, np.abs(xs), "k--", lw=3, alpha=.5, label="|x| (истина)")
plt.plot(xs, [linear_interp(x, y, p) for p in xs], "b", label="линейная")
plt.plot(xs, [lagrange(x, y, p) for p in xs], "r", label="Лагранж")
plt.plot(x, y, "ko", label="узлы")
plt.title("Задача 2. Интерполяция |x|"); plt.xlabel("x"); plt.ylabel("y")
plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig("task2_plot.png")

# Вывод 2: |x| состоит из двух прямых, а излом x = 0 попал в узел, поэтому на каждом отрезке между
# узлами функция линейная и линейная интерполяция точна (ошибка 0 и слева, и справа от нуля).
# Лагранж строит один гладкий многочлен 8-й степени, он не может повторить излом и качается между
# узлами: в x = ±1.75 ошибка 0.53 (около 30%), и сильнее всего она у краёв. Оценка погрешности
# Лагранжа требует непрерывных производных до порядка n+1, а у |x| уже первая производная
# в нуле разрывна. Значит, полином Лагранжа подходит для гладких функций, а для изломов нужна линейная.

plt.show()
