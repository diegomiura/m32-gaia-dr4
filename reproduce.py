"""Rebuild the 26-host analysis from verified inputs in a fresh directory."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
REF = ROOT / "reference"
BUILD = ROOT / "build"
FIGURES = {
    "fig1-distance": "paper_review/figures/fig1-distance",
    "fig2-selection": "quality_search/output/fig2-selection",
    "fig3-ugc8266": "quality_search/output/fig3-candidates",
    "fig4-comparison": "quality_search/output/fig4-comparison",
}


def manifest(path):
    pairs = (line.split("  ", 1) for line in path.read_text().splitlines())
    return {name: digest for digest, name in pairs}


def verify_inputs():
    for folder in ("data", "reference"):
        path = ROOT / folder / "SHA256SUMS"
        expected = manifest(path)
        for name, digest in expected.items():
            file = ROOT / name
            if not file.is_file() or sha256(file.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Missing or changed file: {name}")
        print(f"Verified {len(expected)} files in {folder}/.", flush=True)


def check_paper(archive):
    # Read only the named members. Never extract or compile user-supplied TeX.
    with ZipFile(archive) as paper:
        tex = paper.read("main.tex").decode()
        tables = re.findall(r"\\startdata.*?\\enddata", tex, re.S)
        if "\n\n".join(tables) + "\n" != (REF / "tables.tex").read_text():
            raise SystemExit("The supplied manuscript has different table data.")
        for name in FIGURES:
            member = f"figures/{name}.pdf"
            if paper.read(member) != (REF / member).read_bytes():
                raise SystemExit(f"Different manuscript figure: {member}")
    print("The Overleaf ZIP matches all three table bodies and four figure PDFs.")


def stage(work):
    shutil.copytree(ROOT / "pipeline", work, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "output", "figures", ".DS_Store"))
    for name in manifest(ROOT / "data/SHA256SUMS"):
        dest = work / Path(name).relative_to("data")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    for name in manifest(REF / "results.sha256"):
        (work / name).parent.mkdir(parents=True, exist_ok=True)
    (work / "paper_review/figures").mkdir(parents=True, exist_ok=True)


def run(work, strict):
    env = dict(os.environ, PILOT_ONLINE="0", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(work / ".mpl"), PYTHONNOUSERSITE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name in ("PYTHONOPTIMIZE", "PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    steps = (ROOT / "steps.txt").read_text().splitlines()
    logs = BUILD / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    for index, script in enumerate(steps, 1):
        # Verify protocol products only after recomputing them from scratch.
        if script == "extension/analyze26.py" and not strict:
            shutil.copytree(REF / "protocol", work / "_frozen")
        # Hand the manuscript cells to the final validation stages only.
        if script == "quality_search/check_paper.py":
            shutil.copyfile(REF / "tables.tex", work / "tables.tex")
        log = logs / (script.replace("/", "-") + ".log")
        print(f"[{index:02}/{len(steps)}] {script}", flush=True)
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "tools/offline.py"), script],
                cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT,
            )
        if result.returncode:
            print(log.read_text(errors="replace")[-2400:], file=sys.stderr)
            raise SystemExit(f"{script} failed. See {log}")


def collect(work, strict):
    results = manifest(REF / "results.sha256")
    from pipeline.extension.catalog_check import equivalent

    for saved in (REF / "catalogs").glob("*.csv"):
        equivalent(work / "quality_search/output" / saved.name, saved)
    differences = []
    for name, digest in results.items():
        if sha256((work / name).read_bytes()).hexdigest() != digest:
            differences.append(name)
    print(f"{len(results) - len(differences)}/{len(results)} CSV files match byte for byte.")
    for name, source in FIGURES.items():
        file = work / (source + ".pdf")
        if not file.read_bytes().startswith(b"%PDF-") or file.stat().st_size < 1000:
            raise SystemExit(f"Invalid figure: {file}")
        if file.read_bytes() != (REF / f"figures/{name}.pdf").read_bytes():
            differences.append(source + ".pdf")
    if differences:
        print("Byte differences (inspect platform, fonts and numerical libraries):")
        print("\n".join(differences))
        if strict:
            raise SystemExit("Strict comparison failed.")
    else:
        print("All four figure PDFs match the manuscript byte for byte.")
    # Publish results only after all analysis and validation steps succeed.
    for name in results:
        dest = BUILD / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / name, dest)
    for folder in ("figures", "tables"):
        (BUILD / folder).mkdir(exist_ok=True)
    for name, source in FIGURES.items():
        for suffix in (".pdf", ".png"):
            shutil.copyfile(work / (source + suffix), BUILD / "figures" / (name + suffix))
    for index in (1, 2, 3):
        name = f"table{index}.tex"
        shutil.copyfile(work / name, BUILD / "tables" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="verify stored inputs and references only")
    checks.add_argument("--strict", action="store_true", help="require byte-identical CSVs and PDF figures")
    parser.add_argument("--paper", type=Path, help="also compare an Overleaf ZIP to the reference tables and figures")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run Python without -O. The science checks use assertions.")
    start = monotonic()
    verify_inputs()
    if args.paper:
        check_paper(args.paper)
    if args.check:
        return
    with tempfile.TemporaryDirectory(prefix="m32-") as tmp:
        work = Path(tmp)
        stage(work)
        run(work, args.strict)
        collect(work, args.strict)
    print(f"Verified the 26-host search in {monotonic() - start:.0f} s. Outputs in {BUILD}")


if __name__ == "__main__":
    main()
