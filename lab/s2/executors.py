"""Section 2 · ways to run N tasks.  YOU EDIT THIS FILE.

Every runner takes the same arguments and returns the list of results in task order:
    run_xxx(fn, tasks, n) -> list
where `tasks` is a list of tuples of ints and `fn(*task)` does one unit of work.

Status:
    run_sequential   given
    run_threads      given
    run_processes    FIXED: the old version sent a `lambda` to the workers. A lambda has no importable
                     name, so pickle cannot send it to a process started with `spawn`.
                     The fix is a module-level helper `_call` that spawn can import by name.
    run_async        DONE: asyncio.Semaphore(n) caps requests in flight, gather() keeps task order.
"""
from __future__ import annotations

import asyncio
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def run_sequential(fn, tasks, n=1):
    return [fn(*t) for t in tasks]


def run_threads(fn, tasks, n):
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(lambda t: fn(*t), tasks))


def _call(fn, task):
    """Runs inside the worker process. Defined at module level so `spawn` can import it by name."""
    return fn(*task)


def run_processes(fn, tasks, n):
    tasks = list(tasks)
    if not tasks:
        return []
    # Force `spawn` on every OS so Linux behaves like Windows/macOS. `fn` must be a top-level function.
    ctx = mp.get_context("spawn")
    # Small chunks keep the load balanced; bigger chunks cut the pickling cost of many tiny tasks.
    chunk = max(1, len(tasks) // (n * 4))
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as ex:
        # ex.map keeps results in task order.
        return list(ex.map(_call, [fn] * len(tasks), tasks, chunksize=chunk))


async def run_async(afn, tasks, n):
    """Run `afn(*task)` coroutines with at most n in flight. Return results in task order."""
    sem = asyncio.Semaphore(n)

    async def one(t):
        async with sem:          # at most n coroutines hold the semaphore at the same time
            return await afn(*t)

    # gather() returns results in the order of the awaitables passed in, not in completion order.
    return list(await asyncio.gather(*(one(t) for t in tasks)))


RUNNERS = {"sequential": run_sequential, "threads": run_threads, "processes": run_processes}
