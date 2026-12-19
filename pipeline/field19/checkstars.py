from fetch import *
from followup import base
import pandas as pd

s = pd.read_csv(RAW.parent / "output/profiles.csv")
stars = s[
    (s.image == "ps1_i")
    & (s.bg1 == 3)
    & (s.order == 1)
    & s.ok
    & (~s.target)
    & (s.dist < 120)
]
for star in stars.sid:
    jobs[str(star)] = (
        f"epoch_{star}.csv",
        base,
        dict(
            RETRIEVAL_TYPE="EPOCH_PHOTOMETRY",
            ID=str(star),
            RELEASE="Gaia DR4",
            FORMAT="csv",
        ),
    )
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, list(stars.sid.astype(str))))
