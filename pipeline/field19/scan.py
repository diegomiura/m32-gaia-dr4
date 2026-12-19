from fetch import *

keys = []
for i in [1, 2]:
    key = f"scan{i}"
    cols = ",".join(
        x + str(i) for x in ["bjd_fov", "ra_fov", "dec_fov", "scan_angle_fov"]
    )
    query = f"SELECT {cols} FROM gaiadr4.commanded_scan_law WHERE ra_fov{i} BETWEEN 197.1 AND 198.6 AND dec_fov{i} BETWEEN 33.8 AND 35.05"
    jobs[key] = (key + ".csv", esa, dict(gaia(query), MAXREC="10000"), True)
    keys.append(key)
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(fetch, keys))
