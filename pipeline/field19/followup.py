from gaia_extra import *

base = "https://gea.esac.esa.int/data-server/data"
extra = ["vari_summary", "vari_cepheid"]
jobs["dl"] = (
    "dl.xml",
    base,
    dict(ID="Gaia DR4 " + ID, RELEASE="Gaia DR4", LINKING_PARAMETER="SOURCE_ID"),
)
jobs["vari_cepheid"] = (
    "vari_cepheid.csv",
    esa,
    gaia(f"SELECT * FROM gaiadr4.vari_cepheid WHERE source_id={ID}"),
    True,
)
jobs["simbad3"] = (
    "simbad3.csv",
    "https://simbad.unistra.fr/simbad/sim-tap/sync",
    jobs["simbad"][2],
    True,
)
jobs["obs"] = (
    "sdss_spectra.csv",
    "https://skyserver.sdss.org/dr18/SkyServerWS/SearchTools/SqlSearch",
    dict(
        cmd="SELECT specObjID,ra,dec,z,zWarning,class FROM SpecObjAll WHERE ra BETWEEN 197.8465 AND 197.8500 AND dec BETWEEN 34.4240 AND 34.4268",
        format="csv",
    ),
)
if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, extra + ["dl", "simbad3", "obs"]))
