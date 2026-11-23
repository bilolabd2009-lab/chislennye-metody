import timeit
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

N_VALUES = [100, 1_000, 10_000, 100_000]
NUMBER = 1000
REPEAT = 5
TARGET = -1
OUT_PNG = Path(__file__).with_name("hw1_search.png")


def measure_us(data):
    times = timeit.repeat(
        "target in data",
        globals={"target": TARGET, "data": data},
        number=NUMBER,
        repeat=REPEAT,
    )
    return min(times) / NUMBER * 1_000_000


def main():
    results = {"list": [], "set": [], "dict": []}
    for n in N_VALUES:
        results["list"].append(measure_us(list(range(n))))
        results["set"].append(measure_us(set(range(n))))
        results["dict"].append(measure_us({i: i for i in range(n)}))

    header = f"{'n':>8} | {'list, мкс':>11} | {'set, мкс':>10} | {'dict, мкс':>10} | {'set быстрее':>11} | {'dict быстрее':>12}"
    print(header)
    print("-" * len(header))
    for i, n in enumerate(N_VALUES):
        t_list, t_set, t_dict = results["list"][i], results["set"][i], results["dict"][i]
        print(
            f"{n:>8} | {t_list:>11.4f} | {t_set:>10.4f} | {t_dict:>10.4f} | "
            f"{t_list / t_set:>10.1f}x | {t_list / t_dict:>11.1f}x"
        )

    fig, ax = plt.subplots(figsize=(8, 5))
    for name, marker in (("list", "o"), ("set", "s"), ("dict", "^")):
        ax.plot(N_VALUES, results[name], marker=marker, label=f"x in {name}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Размер коллекции n")
    ax.set_ylabel("Время одной проверки, мкс")
    ax.set_title("Поиск отсутствующего элемента: list vs set vs dict")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend()
    fig.savefig(OUT_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nГрафик сохранён: {OUT_PNG.name}")
    print("\nВывод:")
    print("1) list ищет перебором: время растёт линейно с n, O(n) в худшем случае (элемента нет).")
    print("2) set и dict ищут по хеш-таблице: линии почти горизонтальные, O(1) независимо от n.")
    print(f"3) При n={N_VALUES[-1]} set быстрее list в {results['list'][-1] / results['set'][-1]:.0f} раз.")
    print("4) set и dict почти одинаковы: set устроен как dict без значений, разница только в константах и памяти.")
    print("5) Если искать существующий элемент в начале списка (target=0), list тоже найдёт его за O(1),")
    print("   поэтому O(n) для list — оценка худшего случая, а не среднего.")


if __name__ == "__main__":
    main()
