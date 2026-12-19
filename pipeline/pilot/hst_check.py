"""Identify public Hubble exposures for the apparent point sources."""
import json
import os
from datetime import datetime, timezone

import pandas as pd
import requests

from archive import RAW, digest, fetch, OUT
from literature import literature


def exposures():
    d = literature()
    rows = []
    for idx in (2, 48):
        obj = d.loc[idx]
        url = "https://mast.stsci.edu/api/v0.1/caom/cone"
        params = dict(ra=round(obj.ra, 8), dec=round(obj.dec, 8), radius=0.0003, format="json")
        f = RAW / f"hst_{idx}.txt"
        if not f.exists():
            if os.getenv("PILOT_ONLINE") != "1":
                raise FileNotFoundError(f)
            r = requests.get(url, params=params, timeout=60)
            r.raise_for_status()
            assert isinstance(r.json(), list)
            f.write_bytes(r.content)
            f.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        url=url,
                        params=params,
                        sha256=digest(r.content),
                        utc=datetime.now(timezone.utc).isoformat(),
                    ),
                    indent=2,
                )
            )
        meta = json.loads(f.with_suffix(".json").read_text())
        assert (
            meta["params"] == params and meta["url"] == url and digest(f.read_bytes()) == meta["sha256"]
        )
        for x in json.loads(f.read_text()):
            if x["obs_collection"] in ["HST", "HLA"] and x["dataproduct_type"] == "image":
                rows.append(
                    {
                        "name": obj["name"],
                        **{
                            key: x.get(key)
                            for key in (
                                "obs_collection",
                                "obs_id",
                                "instrument_name",
                                "filters",
                                "proposal_id",
                                "t_exptime",
                                "dataURL",
                            )
                        },
                    }
                )
    h = pd.DataFrame(rows)
    h.to_csv(OUT / "control_hst.csv", index=False)
    return h


def stamps(hst):
    d = literature()
    for n, dataset, width in [
        (2, "hst_08683_04_wfpc2_f814w_pc", 384),
        (48, "hst_05927_02_wfpc2_f791w_wf", 192),
    ]:
        obj = d.loc[n]
        assert ((hst.name == obj["name"]) & (hst.obs_id == dataset)).any()
        fetch(
            f"hla_{n}",
            "https://hla.stsci.edu/cgi-bin/fitscut.cgi",
            dict(
                red=dataset,
                RA=round(obj.ra, 8),
                Dec=round(obj.dec, 8),
                size=width,
                output_size=384,
                AutoscaleMax=99.97,
            ),
            "jpg",
        )
