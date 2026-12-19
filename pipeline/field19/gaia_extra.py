from fetch import *

keys = [
    "galaxy_candidates",
    "vari_summary",
    "vari_classifier_result",
    "qso_candidates",
    "xp_summary",
    "vari_agn",
]
for k in keys:
    jobs[k] = (
        k + ".csv",
        esa,
        gaia(f"SELECT * FROM gaiadr4.{k} WHERE source_id={ID}"),
        True,
    )
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(fetch, keys))
