import random
import time


def break_for(rl):
    count = 0
    start = time.perf_counter()
    for times in range(100000):
        target = rl[times]
        for i in range(10):
            count += 1
            if i == target:
                break
    end = time.perf_counter()
    print(f"Break for (count={count}) costs {end - start:.6f} seconds.")


def certain_for(rl):
    count = 0
    start = time.perf_counter()
    for times in range(100000):
        for i in range(rl[times] + 1):
            count += 1
    end = time.perf_counter()
    print(f"Certain for (count={count}) costs {end - start:.6f} seconds.")


rl = [random.randint(0, 9) for _ in range(100000)]

break_for(rl)
certain_for(rl)
