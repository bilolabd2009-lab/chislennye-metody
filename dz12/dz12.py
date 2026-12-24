import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


def least_squares_linear(x, y):
    n = len(x)
    a = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x * x) - np.sum(x) ** 2)
    return a, (np.sum(y) - a * np.sum(x)) / n


def weighted_least_squares_linear(x, y, w):
    sw, swx, swy = np.sum(w), np.sum(w * x), np.sum(w * y)
    a = (sw * np.sum(w * x * y) - swx * swy) / (sw * np.sum(w * x * x) - swx ** 2)
    return a, (swy - a * swx) / sw


r2 = lambda y, yh: 1 - np.sum((y - yh) ** 2) / np.sum((y - y.mean()) ** 2)
rmse = lambda y, yh: np.sqrt(np.mean((y - yh) ** 2))

# ===== Задача 1 =====
rng = np.random.default_rng(3)
x = rng.uniform(0, 10, 25)
sigma = np.r_[np.full(10, 0.5), np.full(15, 3.0)]
y = 4 * x - 1 + np.r_[rng.normal(0, 0.5, 10), rng.normal(0, 3.0, 15)]

a1, b1 = least_squares_linear(x, y)
a2, b2 = weighted_least_squares_linear(x, y, 1 / sigma ** 2)
print("polyfit:", np.polyfit(x, y, 1), " curve_fit(sigma):", curve_fit(lambda t, a, b: a * t + b, x, y, sigma=sigma)[0])
print(f"{'Метод':<16}{'a':>8}{'b':>8}{'R²':>8}{'RMSE':>8}")
for name, a, b in [("Обычный МНК", a1, b1), ("Взвешенный МНК", a2, b2)]:
    print(f"{name:<16}{a:>8.4f}{b:>8.4f}{r2(y, a*x+b):>8.4f}{rmse(y, a*x+b):>8.4f}")
print(f"{'Истина':<16}{4.0:>8.4f}{-1.0:>8.4f}")

xs = np.linspace(0, 10, 200)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(x[:10], y[:10], marker="o", label="σ=0.5")
ax[0].scatter(x[10:], y[10:], marker="^", label="σ=3.0")
ax[0].plot(xs, a1 * xs + b1, "r", label="МНК")
ax[0].plot(xs, a2 * xs + b2, "g", label="ВМНК")
ax[0].plot(xs, 4 * xs - 1, "k--", label="истина")
for a, b, c, lab in [(a1, b1, "r", "МНК"), (a2, b2, "g", "ВМНК")]:
    ax[1].scatter(x, y - (a * x + b), c=c, alpha=.6, label=lab)
ax[1].axhline(0, c="k")
for t, a_ in zip(["Модели", "Остатки"], ax): a_.set_title(t); a_.legend(); a_.grid(alpha=.3)
ax[0].set(xlabel="x", ylabel="y"); ax[1].set(xlabel="x", ylabel="остаток y − ŷ")
plt.tight_layout(); plt.savefig("task1_plot.png")

# Вывод 1: на seed=3 обычный МНК случайно ближе к истине (3.957; −0.838), чем взвешенный (3.930; −0.580),
# т.к. ВМНК почти полностью доверяет 10 точным точкам, а они сами немного отклонились от 4x−1.
# ВМНК разумнее в среднем: точки с σ=0.5 получают в 36 раз больший вес, чем с σ=3, и шумные точки
# не тянут прямую. Разброс остатков больше у второй группы (σ=3).
# Допущение: шум независимый, с нулём в среднем и известной дисперсией σᵢ² для каждой точки.

# ===== Задача 2 =====
rng = np.random.default_rng(4)
x = rng.uniform(-3, 3, 50)
y = x ** 3 - 2 * x ** 2 + x + 5 + rng.normal(0, 2, 50)

P = {d: np.polyfit(x, y, d) for d in range(1, 6)}
print(f"\n{'Степень':<8}{'R²':>8}{'RMSE':>8}  коэффициенты")
for d, p in P.items():
    print(f"{d:<8}{r2(y, np.polyval(p, x)):>8.4f}{rmse(y, np.polyval(p, x)):>8.4f}  {np.round(p, 3)}")
print("x=4: ст.3 =", round(np.polyval(P[3], 4), 3), " ст.5 =", round(np.polyval(P[5], 4), 3), " истина = 41")

xs = np.linspace(-3, 3, 300)
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(x, y, c="k", s=15, label="данные")
for d, p in P.items(): ax[0].plot(xs, np.polyval(p, xs), label=f"ст. {d}")
for d in (1, 3, 5): ax[1].scatter(x, y - np.polyval(P[d], x), alpha=.6, label=f"ст. {d}")
ax[1].axhline(0, c="k")
for t, a_ in zip(["Полиномы", "Остатки"], ax): a_.set_title(t); a_.legend(); a_.grid(alpha=.3)
ax[0].set(xlabel="x", ylabel="y"); ax[1].set(xlabel="x", ylabel="остаток y − ŷ")
plt.tight_layout(); plt.savefig("task2_plot.png")

# Вывод 2: адекватна степень 3 — коэффициенты ≈ (1, −2, 1, 5), RMSE ≈ 2 ≈ σ шума, остатки без структуры.
# У степени 1 в остатках видна систематика (недообучение). Степени 4–5 снижают RMSE лишь на тысячные,
# R² почти не растёт — лишние коэффициенты подгоняются под шум (переобучение).
# «Диких» коэффициентов у степени 5 на этих данных нет: лишние почти нулевые (−0.007 и 0.036),
# то есть члены x⁵ и x⁴ модели не нужны.
# Вне данных (x=4) степень 5 даёт 45.71, степень 3 — 44.96 при истине 41: старшие степени уводят прогноз.

# ===== Задача 3 =====
rng = np.random.default_rng(5)
x1, x2 = rng.uniform(0, 5, 100), rng.uniform(0, 5, 100)
y = 2 * x1 + 3 * x2 + 4 + rng.normal(0, 1, 100)

X = np.column_stack([np.ones(100), x1, x2])
beta = np.linalg.solve(X.T @ X, X.T @ y)
beta_np = np.linalg.lstsq(X, y, rcond=None)[0]
true = [4.0, 2.0, 3.0]
print(f"\n{'β':<4}{'МНК':>9}{'NumPy':>9}{'Истина':>8}{'Ошибка':>9}")
for i in range(3):
    print(f"β{i:<3}{beta[i]:>9.4f}{beta_np[i]:>9.4f}{true[i]:>8.1f}{abs(beta[i]-true[i]):>9.4f}")
yh = X @ beta
print(f"R² = {r2(y, yh):.4f}, RMSE = {rmse(y, yh):.4f}")

fig, ax = plt.subplots(1, 2, figsize=(13, 5))
ax[0].scatter(yh, y, s=15); ax[0].plot([yh.min(), yh.max()], [yh.min(), yh.max()], "r--")
ax[0].set(title="y vs ŷ", xlabel="ŷ", ylabel="y")
ax[1].scatter(yh, y - yh, s=15); ax[1].axhline(0, c="r", ls="--")
ax[1].set(title="Остатки", xlabel="ŷ", ylabel="y − ŷ")
plt.tight_layout(); plt.savefig("task3_plot.png")

# Вывод 3: каждый новый фактор — ещё один столбец X; минимизируем ‖y − Xβ‖², откуда XᵀXβ = Xᵀy
# при любом числе столбцов, поэтому формула не меняется. Оценки (4.03; 1.92; 3.08) близки к истине,
# точки лежат у прямой y=ŷ, RMSE ≈ 0.95 ≈ σ. Столбец единиц даёт свободный член β₀:
# без него плоскость проходит через начало координат и оценки β₁, β₂ смещаются.

plt.show()
