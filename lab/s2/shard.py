"""Section 2 · stage 5b · how parcels are split across worker processes.  YOU EDIT THIS FILE.

Each worker process receives the FULL list of parcel ids and keeps only the ones where
shard_of(shard_key(parcel), n) == its rank. Run `python run.py s2 shard` and read the report:
every parcel must be processed exactly once, and no worker should carry most of the load.

There were two separate problems:
  1. hash(str) is salted per process (PYTHONHASHSEED), so two workers disagree about which shard
     a key belongs to. Some parcels were taken by nobody (missing) or by two workers (duplicate).
     Fix: a hash that is the same in every process (sha1 of the bytes).
  2. The key was the depot only. HCM alone holds ~45 % of parcels, so one worker carried far more.
     Fix: use the whole parcel id (it is unique), so keys spread evenly.
"""
from __future__ import annotations

import hashlib


def shard_key(parcel_id: str) -> str:
    # parcel ids look like "HCM-0042-0000137": depot - route - sequence. The whole id is unique,
    # so hashing it spreads parcels evenly instead of piling a whole depot on one worker.
    return parcel_id


def shard_of(key: str, n: int) -> int:
    # Stable across processes and machines (hash() is not: it is salted per process).
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % n
