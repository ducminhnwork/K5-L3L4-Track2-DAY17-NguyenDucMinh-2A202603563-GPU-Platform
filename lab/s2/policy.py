"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting (and on how fast it arrives), not on CPU.

    Why not CPU: an IO-bound worker is only ~15 % CPU even when it is 100 % busy, so the CPU
    signal never says "overloaded" while the queue grows. The queue does.

    Each decision (every DECIDE_EVERY seconds) we compute the TOTAL number of workers we want,
    counting workers that are still starting (they help soon) exactly once:

        arrival rate   lam = served in the last second + (change in backlog) / (seconds since last decision)
        smooth + trend lam_s = EMA(lam);  ahead = lam_s + max(0, slope) * min(cold_s, LOOK_S)
                       (a worker ordered now only helps after cold_s, so we plan for the rate
                        expected when it becomes ready)
        steady need    ahead / (capacity * UTIL)
        drain need     backlog / (capacity * DRAIN_S)          (clear the queue in about DRAIN_S seconds)
        desired        ceil(steady need + drain need)

    Scale-up is immediate. Scale-down only after the recommendation has stayed lower for
    HOLD_X * cold_s seconds: dropping a worker and ordering it back costs one more cold start.
    Nothing here depends on a particular trace seed.
    """
    UTIL, DRAIN_S, HOLD_X, LOOK_S, EMA = 0.85, 5.0, 0.75, 20.0, 0.5
    cap = obs.capacity
    current = obs.ready + obs.starting

    prev = mem.get("prev")
    if prev is None:
        lam = obs.running + obs.waiting            # first look: assume the backlog arrived just now
    else:
        dt = max(1e-9, obs.t - prev[0])
        lam = obs.running + (obs.waiting - prev[1]) / dt
    mem["prev"] = (obs.t, obs.waiting)
    lam = max(0.0, lam)

    smooth = EMA * lam + (1 - EMA) * mem.get("smooth", lam)
    slope = (smooth - mem.get("smooth_prev", smooth)) / DECIDE_EVERY
    mem["smooth"], mem["smooth_prev"] = smooth, smooth

    ahead = smooth + max(0.0, slope) * min(obs.cold_s, LOOK_S)
    desired = math.ceil(ahead / (cap * UTIL) + obs.waiting / (cap * DRAIN_S))
    desired = max(MIN_WORKERS, min(MAX_WORKERS, desired))

    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    window = HOLD_X * obs.cold_s
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = min(current, max(d for _, d in hist))
    return desired


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
