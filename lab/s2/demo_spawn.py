"""Run me:  python run.py s2 spawn      (or: python -m lab.s2.demo_spawn)

Works on some Linux setups, breaks on Windows/macOS. Read the error, then fix THIS file
so it works everywhere. Do not change the start method.

What was wrong: with `spawn`, every worker is a fresh Python that IMPORTS this file again.
The old file created the pool at import time, so each worker tried to create its own pool
("An attempt has been made to start a new process before the current process has finished
its bootstrapping phase"). The fix: put everything that starts processes under
`if __name__ == "__main__":`. `square` stays at module level so the workers can import it.
"""
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor


def square(x):
    return x * x


def main():
    print(f"pid {os.getpid()} starting a pool")
    with ProcessPoolExecutor(2) as pool:
        print(list(pool.map(square, range(8))))


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)   # same start method as before, now only in the parent
    main()
