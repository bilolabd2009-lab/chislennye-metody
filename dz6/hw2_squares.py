import timeit
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_VALUES = [50_000, 200_000, 800_000]
REPEAT = 5
OUT_PNG = Path(__file__).with_name("hw2_squares.png")

METHODS = {
    "Цикл с append": "out = []\nfor i in range(N):\n    out.append(i*i)",
    "List comprehension": "out = [i*i for i in range(N)]",
    "map + lambda": "out = list(map(lambda i: i*i, range(N)))",
}


def measure_time(stmt, n):
    return min(timeit.repeat(stmt, globals={"N": n}, number=1, repeat=REPEAT))


def measure_peak_mb(stmt, n):
    tracemalloc.start()
    exec(stmt, {"N": n})
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / (1024 * 1024)


def main():
    times = {name: [] for name in METHODS}
    memory = {name: [] for name in METHODS}
    for n in N_VALUES:
        for name, stmt in METHODS.items():
            times[name].append(measure_time(stmt, n))
            memory[name].append(measure_peak_mb(stmt, n))

    header = f"{'N':>8} | {'способ':<20} | {'время, мс':>10} | {'пик памяти, МБ':>15}"
    print(header)
    print("-" * len(header))
    for i, n in enumerate(N_VALUES):
        for name in METHODS:
            print(f"{n:>8} | {name:<20} | {times[name][i] * 1000:>10.2f} | {memory[name][i]:>15.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for name in METHODS:
        ax1.plot(N_VALUES, [t * 1000 for t in times[name]], "o-", label=name)
    ax1.set_xlabel("N")
    ax1.set_ylabel("Время, мс (min из 5)")
    ax1.set_title("Время создания списка квадратов")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    x = range(len(N_VALUES))
    width = 0.25
    for i, name in enumerate(METHODS):
        ax2.bar([xi + (i - 1) * width for xi in x], memory[name], width, label=name)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([f"N={n}" for n in N_VALUES])
    ax2.set_ylabel("Пиковая память, МБ")
    ax2.set_title("Пиковая память (tracemalloc)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nДашборд сохранён: {OUT_PNG.name}")
    print("\nВывод:")
    print("а) По памяти все способы равны: результат один и тот же список из N int.")
    print("б) List comprehension быстрее всех: нет N вызовов метода append, цикл выполняется на уровне C.")
    print("в) map + lambda медленнее comprehension: на каждый элемент тратится вызов функции lambda.")


if __name__ == "__main__":
    main()
