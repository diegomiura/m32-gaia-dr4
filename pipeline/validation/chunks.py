"""Bounded batches of archived cone queries (no TAP upload required)."""
import os
import pandas as pd
from collect import A
from inputs import parents
from concurrent.futures import ThreadPoolExecutor


def batch(key, d, online=False):
    def part(j):
        return A.gaia(key + str(j), A.cones(d.iloc[j : j + 72], 16))

    with ThreadPoolExecutor(max_workers=2 if online else 1) as pool:
        parts = list(pool.map(part, range(0, len(d), 72)))
    return pd.concat(parts, ignore_index=True).drop_duplicates("source_id").reset_index(drop=True)


if __name__ == "__main__":
    os.environ["PILOT_ONLINE"] = "1"
    g, v = parents()
    for key, d in [("gcone", g), ("vcone", v)]:
        print(len(batch(key, d, True)), flush=True)
