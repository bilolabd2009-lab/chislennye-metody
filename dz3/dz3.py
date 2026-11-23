from fractions import Fraction

import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=110)


def title(text):
    print("\n" + "=" * 70)
    print(text)
    print("=" * 70)


def explain(*lines):
    print("Объяснение:")
    for line in lines:
        print("  " + line)


def try_show(label, fn):
    try:
        result = fn()
        print(f"{label} -> {result}")
    except Exception as e:
        print(f"{label} -> {type(e).__name__}: {e}")


def task1():
    title("Задача 1. Инвентаризация массива")
    a = np.arange(60).reshape(3, 4, 5)
    print("shape:", a.shape)
    print("ndim:", a.ndim)
    print("size:", a.size)
    print("dtype:", a.dtype)
    print("strides:", a.strides)
    print("C_CONTIGUOUS:", a.flags["C_CONTIGUOUS"])
    s0, s1, s2 = a.strides
    explain(
        f"strides = {a.strides}: сколько байт пройти в памяти, чтобы сдвинуться на 1 по оси.",
        f"По оси 2 (столбец) — {s2} байт = один int64; по оси 1 (строка) — {s1} = 5 элементов × {s2};",
        f"по оси 0 (блок) — {s0} = 4 строки × 5 элементов × {s2}. size = 3·4·5 = 60 — произведение формы.",
    )


def task2():
    title("Задача 2. int vs float — тихая ловушка")
    a = np.array([1, 2, 3, 4])
    print("a / 2   =", a / 2)
    print("a // 2  =", a // 2)
    print("a / 2.0 =", a / 2.0)
    print("a.dtype =", a.dtype, "| (a / 2).dtype =", (a / 2).dtype, "| (a // 2).dtype =", (a // 2).dtype)
    print("a после операций =", a)
    b = np.array([1, 2, 3], dtype=np.int8)
    with np.errstate(over="ignore"):
        c = b + 127
    print("b + 127 =", c, c.dtype)
    explain(
        "a / 2 создаёт новый массив float64, а исходный a не трогает — операция не in-place.",
        "int8 хранит только −128..127: 1 + 127 = 128 переполняется и «заворачивается» в −128 (по модулю 256).",
        "NumPy не падает: целочисленная арифметика на C работает по модулю 2^k без проверки ради скорости.",
    )


def task3():
    title("Задача 3. float32 vs float64 — реальная точность")
    err32 = float(np.float32(0.1)) - 0.1
    err64 = float(np.float64(0.1)) - 0.1
    print("float(np.float32(0.1)) - 0.1 =", repr(err32), f"= {err32:.20e}")
    print("float(np.float64(0.1)) - 0.1 =", repr(err64), f"= {err64:.20e}")
    true32 = abs(Fraction(float(np.float32(0.1))) - Fraction(1, 10))
    true64 = abs(Fraction(float(np.float64(0.1))) - Fraction(1, 10))
    print(f"точная ошибка float32 от 1/10: {float(true32):.3e}")
    print(f"точная ошибка float64 от 1/10: {float(true64):.3e}")
    print(f"float32 ошибается больше в {float(true32 / true64):.3e} раз")
    print("машинный эпсилон: float32", np.finfo(np.float32).eps, "| float64", np.finfo(np.float64).eps)
    explain(
        "Разность с 0.1 для float64 равна 0, потому что 0.1 в Python — уже тот же float64;",
        "поэтому ошибку считаем относительно точной дроби 1/10: float32 хуже примерно в 3·10^8 раз (~7 знаков против ~16).",
        "float32 допустим для графики, нейросетей, грубых измерений; недопустим для накопления сумм,",
        "плохо обусловленных систем, вычитания близких чисел и итераций с малым шагом.",
    )


def task4():
    title("Задача 4. Явный dtype при создании")
    arrays = {
        "zeros float64": np.zeros((2, 3), dtype=np.float64),
        "zeros float32": np.zeros((2, 3), dtype=np.float32),
        "ones int16": np.ones((2, 3), dtype=np.int16),
        "full 7 uint8": np.full((2, 3), 7, dtype=np.uint8),
    }
    for name, arr in arrays.items():
        print(f"{name:<14} dtype={str(arr.dtype):<8} nbytes={arr.nbytes}")
    big64 = np.zeros((1000, 1000), dtype=np.float64).nbytes
    big32 = np.zeros((1000, 1000), dtype=np.float32).nbytes
    print(f"(1000, 1000): float64 = {big64} Б, float32 = {big32} Б, экономия = {big64 - big32} Б ({(big64 - big32) / 2**20:.2f} МБ)")
    explain(
        "Память = число элементов × itemsize: float32 вдвое компактнее float64 и быстрее читается из памяти,",
        "но даёт ~7 значащих цифр вместо ~16. Компромисс: float32 — когда данных много и точность не критична,",
        "float64 — по умолчанию в численных методах.",
    )


def task5():
    title("Задача 5. Цепочка reshape")
    a = np.arange(24)
    current = a
    for shape in [(4, 6), (2, 3, 4), (2, 2, 6), (24,)]:
        current = current.reshape(shape)
        print(f"shape={current.shape!s:<10} данные те же: {np.array_equal(a, current.ravel())}, view: {np.shares_memory(a, current)}")
    t = a.reshape(4, 6).T
    r = t.reshape(24)
    print("reshape после .T — общая память с исходным:", np.shares_memory(t, r))
    explain(
        "reshape меняет только shape и strides, а данные лежат в памяти подряд — поэтому обычно это view без копии.",
        "Копия нужна, когда новый порядок элементов нельзя описать шагами по старому буферу,",
        "например после .T или среза с шагом: массив не C-непрерывный, и reshape вынужден скопировать.",
    )


def task6():
    title("Задача 6. flatten vs ravel — копия или view")
    M = np.arange(12).reshape(3, 4)
    f = M.flatten()
    r = M.ravel()
    print("f.base is None:", f.base is None)
    print("r.base is not None:", r.base is not None, "| r и M делят память:", np.shares_memory(r, M))
    print("f и M делят память:", np.shares_memory(f, M))
    f[0] = 999
    print("после f[0] = 999, M[0, 0] =", M[0, 0])
    r[1] = 888
    print("после r[1] = 888, M[0, 1] =", M[0, 1])
    explain(
        "flatten всегда возвращает новую копию — её изменения не трогают M.",
        "ravel по возможности возвращает view — запись в него меняет M.",
        "ravel — когда нужно только читать и важны скорость/память; flatten — когда будем менять результат.",
    )


def task7():
    title("Задача 7. newaxis, squeeze, транспонирование")
    v = np.arange(5)
    print("v[:, None].shape =", v[:, None].shape, " — добавили ось столбца: вектор стал столбцом 5×1")
    print("v[None, :].shape =", v[None, :].shape, " — добавили ось строки: вектор стал строкой 1×5")
    print("np.squeeze(v[:, None]).shape =", np.squeeze(v[:, None]).shape, " — убрали оси длины 1")
    T = np.arange(6).reshape(2, 3).T
    print("np.arange(6).reshape(2, 3).T: shape =", T.shape, " — строки и столбцы поменялись местами")
    print(T)
    s = v[:, None] + v[None, :]
    print("v[:, None] + v[None, :]: shape =", s.shape)
    print(s)
    print("v[:, None] * v[None, :] — таблица умножения:")
    print(v[:, None] * v[None, :])
    explain(
        "Столбец (5,1) и строка (1,5) по broadcasting растягиваются до (5,5): элемент [i, j] = v[i] + v[j].",
        "Это таблица сложения; с * вместо + получается таблица умножения.",
    )


def task8():
    title("Задача 8. Транспонирование без копии")
    A = np.arange(6).reshape(2, 3)
    B = A.T
    print("B.base is not None:", B.base is not None, "| B и A делят память:", np.shares_memory(A, B))
    print("A.strides =", A.strides, "| B.strides =", B.strides)
    B[0, 1] = 999
    print("после B[0, 1] = 999:")
    print(A)
    explain(
        "A изменился: .T не копирует данные, а просто меняет местами shape и strides.",
        "Буфер тот же, читается в другом порядке, поэтому транспонирование стоит O(1) по времени и памяти.",
    )


def task9():
    title("Задача 9. Поэлементно vs матричное")
    A = np.arange(6).reshape(2, 3)
    B = np.arange(6).reshape(3, 2)
    print("A @ B, shape", (A @ B).shape)
    print(A @ B)
    print("A.T @ B.T, shape", (A.T @ B.T).shape)
    print(A.T @ B.T)
    print("A * A, shape", (A * A).shape)
    print(A * A)
    try_show("A * B", lambda: A * B)
    D = np.diag([2, 3])
    E = np.diag([4, 5])
    print("D * E =\n", D * E)
    print("D @ E =\n", D @ E)
    print("совпадают:", np.array_equal(D * E, D @ E))
    explain(
        "* — поэлементное умножение, формы должны совпадать или быть совместимы по broadcasting;",
        "(2,3) и (3,2) несовместимы, поэтому A * B — ValueError. @ — матричное: (2,3)@(3,2) → (2,2).",
        "Для диагональных матриц внедиагональные элементы 0, поэтому * и @ дают одно и то же.",
    )


def task10():
    title("Задача 10. axis=0 vs axis=1")
    M = np.arange(12).reshape(3, 4)
    print(M)
    print("M.sum(axis=0)    =", M.sum(axis=0), " — свернули строки: сумма каждого столбца")
    print("M.sum(axis=1)    =", M.sum(axis=1), " — свернули столбцы: сумма каждой строки")
    print("M.mean(axis=0)   =", M.mean(axis=0), " — среднее по каждому столбцу")
    print("M.mean(axis=1)   =", M.mean(axis=1), " — среднее по каждой строке")
    print("M.argmax(axis=0) =", M.argmax(axis=0), " — номер строки с максимумом в каждом столбце")
    print("M.argmax(axis=1) =", M.argmax(axis=1), " — номер столбца с максимумом в каждой строке")
    small = np.array([[1, 2], [10, 20]])
    print("проверка на [[1, 2], [10, 20]]: sum(axis=0) =", small.sum(axis=0), "= [1+10, 2+20] — по столбцам")
    explain("axis — ось, которая исчезает: axis=0 сворачивает строки и даёт результат на каждый столбец.")


def task11():
    title("Задача 11. keepdims и broadcasting")
    X = np.random.default_rng(42).normal(size=(5, 3))
    print("X.mean(axis=0).shape =", X.mean(axis=0).shape)
    print("X.mean(axis=0, keepdims=True).shape =", X.mean(axis=0, keepdims=True).shape)
    print("(X - X.mean(axis=0)).shape =", (X - X.mean(axis=0)).shape)
    print("(X - X.mean(axis=0, keepdims=True)).shape =", (X - X.mean(axis=0, keepdims=True)).shape)
    print("X.std(axis=1).shape =", X.std(axis=1).shape, "| с keepdims:", X.std(axis=1, keepdims=True).shape)
    try_show("X - X.mean(axis=1) без keepdims", lambda: (X - X.mean(axis=1)).shape)
    Z = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)
    print("средние по строкам:", Z.mean(axis=1))
    print("std по строкам:    ", Z.std(axis=1))
    explain(
        "Для столбцов keepdims не обязателен: форма (3,) сама выравнивается с (5,3) справа.",
        "Для строк форма (5,) выравнивается с последней осью (3) и даёт ошибку; keepdims оставляет (5,1),",
        "и вычитание идёт построчно. keepdims сохраняет свёрнутую ось длиной 1, чтобы broadcasting шёл по нужной оси.",
    )


def task12():
    title("Задача 12. Срез — view, не копия")
    a = np.arange(10)
    b = a[2:5]
    b[0] = 999
    print("после b = a[2:5]; b[0] = 999:  a =", a)
    a = np.arange(10)
    c = a[2:5].copy()
    c[0] = 999
    print("после c = a[2:5].copy(); c[0] = 999:  a =", a)
    big = np.zeros(10_000_000)
    window = big[1000:2000]
    print(f"view на 1000 элементов из массива {big.nbytes / 2**20:.0f} МБ занимает новых байт: {window.nbytes if window.base is None else 0}")
    explain(
        "Срез — view: изменение b портит исходный a, а после .copy() оригинал остаётся целым.",
        "В численных методах это опасно: «обрезали» данные, нормировали на месте — и испортили эксперимент,",
        "повторный расчёт по a даст другой результат. Плюс view — окно в большом массиве без копирования (экономия памяти);",
        "минус — незаметная порча данных, если срез меняют на месте.",
    )


def task13():
    title("Задача 13. Булева маска и fancy indexing")
    a = np.random.default_rng(0).normal(size=20)
    print("a =", a)
    print("a[a > 0]: элементов", a[a > 0].size)
    print("a[(a > -1) & (a < 1)]: элементов", a[(a > -1) & (a < 1)].size)
    print("a[[0, 5, 10, 15]] =", a[[0, 5, 10, 15]], " — fancy indexing: выбор по списку индексов (копия)")
    print("a[np.abs(a) > 2] =", a[np.abs(a) > 2], " — выбросы")
    try_show("a[a > 0] & (a < 1)", lambda: a[a > 0] & (a < 1))
    try_show("a > 0 & a < 1", lambda: a > 0 & a < 1)
    print("(a > 0) & (a < 1): элементов", ((a > 0) & (a < 1)).sum())
    a[a < 0] = 0
    print("после a[a < 0] = 0:", a)
    explain(
        "a[a > 0] — это уже массив float, а & — побитовое И, для float не определено (TypeError);",
        "к тому же длины не совпадают. & связывает сильнее, чем > и <, поэтому без скобок тоже ошибка.",
        "(a > 0) & (a < 1) — две булевы маски одинаковой длины, & даёт поэлементное И.",
    )


def task14():
    title("Задача 14. Broadcasting в реальной задаче")
    X = np.random.default_rng(1).normal(size=(100, 3))
    X_norm = (X - X.mean(axis=0)) / X.std(axis=0)
    print("X_norm.mean(axis=0) =", X_norm.mean(axis=0))
    print("X_norm.std(axis=0)  =", X_norm.std(axis=0))
    D = np.sqrt(((X_norm[:, None, :] - X_norm[None, :, :]) ** 2).sum(axis=2))
    print("D.shape =", D.shape)
    print("диагональ ≈ 0:", np.allclose(np.diag(D), 0))
    print("симметрична:", np.allclose(D, D.T))
    i, j = 3, 17
    print(f"проверка D[{i}, {j}] через np.linalg.norm:", np.isclose(D[i, j], np.linalg.norm(X_norm[i] - X_norm[j])))
    explain(
        "(100,1,3) − (1,100,3) по broadcasting даёт (100,100,3) — все попарные разности;",
        "сумма квадратов по оси признаков и корень дают матрицу расстояний без единого цикла.",
    )


def task15():
    title("Задача 15. Полный кейс: загрузка → выборка → reshape → агрегация → нормировка")
    rng = np.random.default_rng(42)
    raw = rng.normal(loc=20, scale=2, size=(30, 4))
    raw[7, 2] = 100
    print("1) shape =", raw.shape, "| dtype =", raw.dtype, "| size =", raw.size)

    mask = np.abs(raw - raw.mean(axis=0)) > 3 * raw.std(axis=0)
    print("2) выбросов:", mask.sum(), "| где:", [(int(i), int(j)) for i, j in zip(*np.nonzero(mask))])

    clean = raw.copy()
    clean[mask] = np.nan
    col_mean = np.nanmean(clean, axis=0)
    clean = np.where(np.isnan(clean), col_mean, clean)
    print("3) средние по столбцам без выбросов:", col_mean, "| raw[7, 2] стал", round(clean[7, 2], 4))

    back = clean.T.T
    print("4) .T даёт форму", clean.T.shape, "| .T.T совпадает с исходным:", np.array_equal(clean, back))

    flat = clean.ravel()
    restored = flat.reshape(30, 4)
    print("5) ravel →", flat.shape, "| reshape(30, 4) совпадает:", np.array_equal(clean, restored))

    mean = clean.mean(axis=0)
    std = clean.std(axis=0)
    print("6) средние по датчикам:", mean)
    print("   std по датчикам:     ", std)

    norm = (clean - mean) / std
    print("7) после нормировки: средние ≈", norm.mean(axis=0), "| std ≈", norm.std(axis=0))
    print("   исходный raw не тронут: raw[7, 2] =", raw[7, 2])
    explain(
        "copy() понадобился перед заменой выбросов на nan, иначе испортили бы исходные измерения raw.",
        "Broadcasting сработал трижды: при поиске выбросов (30,4) − (4,), в np.where со средним (4,) и при нормировке.",
        "Ошибка формы могла возникнуть, если бы считали по axis=1 (получили бы (30,), не совместимое с (30,4))",
        "или делали reshape в форму с другим числом элементов, например (4, 31).",
    )


def main():
    for task in (task1, task2, task3, task4, task5, task6, task7, task8,
                 task9, task10, task11, task12, task13, task14, task15):
        task()


if __name__ == "__main__":
    main()
