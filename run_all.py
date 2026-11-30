"""
run_all.py -- reruns all reproduction notebooks of the article with one command.

Usage (from this folder, in a terminal or Anaconda Prompt):
    python run_all.py                    # check the environment, then run notebooks 01-09 and 11 in order
    python run_all.py 02 04              # only notebooks 02 and 04
    python run_all.py --check            # only check the environment and data, without running
    python run_all.py --skip 05          # all except notebook 05 (simulation)

Notebook 00 (extraction from the raw file, optional) and notebook 10 (R, kernel "ir") are not run by this script.

Each notebook is run from the start in a fresh kernel and saved with its new outputs in the same file.
If a notebook fails, the version with the error message is saved as <name>.FAILED.ipynb, the original file
is not overwritten, and the next notebook is still run. A summary is written to results/LOG_run_all.csv.

Close the notebook tabs in Jupyter/VS Code before running this script, so that the new results are not
overwritten by an older version that is still open.
"""
import argparse
import re
import importlib
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"

# Package versions used to create the archived results (November 2026). Other versions usually work,
# but the optimization results of zero-inflated models may differ slightly.
REFERENCE_VERSIONS = {"numpy": "2.5.3", "pandas": "3.0.5", "scipy": "1.18.1", "statsmodels": "0.15.0", "matplotlib": "3.11.2"}

# Approximate run time in the test environment (minutes); on a laptop it can be 2-3 times longer.
EST_MINUTES = {"01": 1, "02": 10, "03": 5, "04": 6, "05": 4, "06": 1, "07": 3, "08": 4, "09": 3, "11": 1}


def check_environment():
    print("=" * 70)
    print(f"Python {platform.python_version()} | {platform.platform()}")
    ok = True
    for package, ref in REFERENCE_VERSIONS.items():
        try:
            v = importlib.import_module(package).__version__
            note = "" if v == ref else f"   (archived results: {ref})"
            print(f"  {package:12s} {v}{note}")
        except ImportError:
            print(f"  {package:12s} NOT INSTALLED  -> pip install {package}")
            ok = False
    for package in ["nbformat", "nbclient", "ipykernel"]:
        try:
            importlib.import_module(package)
        except ImportError:
            print(f"  {package:12s} NOT INSTALLED  -> pip install {package}")
            ok = False

    print("\nData and folders:")
    v20 = HERE / "data" / "V20_features_per_minute_per_label.csv"
    cache = HERE / "data" / "original_data_cache"
    for name, p, required in [
        ("count_models.py and revision_tools.py", HERE / "revision_tools.py", True),
        ("Per-minute data V20", v20, True),
        ("Aggregates R04 (NetFlow per subnet/label)", cache / "R04_netflow_per_minute_subnet_label.csv", True),
        ("Aggregates R05 (original UNSW-NB15 per minute)", cache / "R05_unsw_original_per_minute.csv", True),
        ("Compact ground truth R05c", cache / "R05c_ground_truth_compact.csv.gz", True),
        ("Raw NetFlow-v3 file (optional)", HERE.parent / "Data_Set" / "NF-UNSW-NB15-v3" / "data" / "NF-UNSW-NB15-v3.csv", False),
        ("Original UNSW-NB15 (optional)", HERE.parent / "Data_Set" / "UNSW-NB15-original" / "UNSW-NB15_1.csv", False),
    ]:
        exists = p.exists()
        print(f"  [{'found' if exists else ('MISSING' if required else 'not found')}] {name}")
        ok = ok and (exists or not required)
    print("=" * 70)
    return ok


def run_notebook(path, timeout_seconds):
    import nbformat
    from nbclient import NotebookClient
    nb = nbformat.read(path, as_version=4)
    kernel = nb.metadata.get("kernelspec", {}).get("name", "python3")
    client = NotebookClient(nb, timeout=timeout_seconds, kernel_name=kernel,
                            resources={"metadata": {"path": str(path.parent)}})
    t0 = time.time()
    try:
        client.execute()
        nbformat.write(nb, path)
        failed = path.with_name(path.stem + ".FAILED.ipynb")
        if failed.exists():
            failed.unlink()
        return "success", time.time() - t0, ""
    except Exception as e:                                   # save the failed version separately; do not overwrite the archive
        nbformat.write(nb, path.with_name(path.stem + ".FAILED.ipynb"))
        message = re.sub(r"\x1b\[[0-9;]*m", "", str(e)).strip().splitlines()   # remove terminal colour codes
        return "FAILED", time.time() - t0, (message[-1] if message else repr(e))[:300]


def main():
    ap = argparse.ArgumentParser(description="Rerun the reproduction notebooks of the article.")
    ap.add_argument("numbers", nargs="*", help="notebook numbers, e.g. 01 03 (default: all)")
    ap.add_argument("--skip", nargs="*", default=[], help="notebook numbers to skip")
    ap.add_argument("--check", action="store_true", help="only check the environment and data")
    ap.add_argument("--timeout", type=int, default=7200, help="time limit per cell (seconds), default 7200")
    a = ap.parse_args()

    ok = check_environment()
    if a.check:
        return
    if not ok:
        print("A required package or data file is missing. Fix this first, then run again.")
        sys.exit(1)

    candidates = sorted(p for p in HERE.glob("[01][0-9]_*.ipynb")
                        if ".FAILED" not in p.name and not p.name.startswith(("00_", "10_")))   # 00 optional, 10 = R notebook
    selected = [p for p in candidates if (not a.numbers or p.name[:2] in a.numbers) and p.name[:2] not in a.skip]
    if not selected:
        print("No matching notebook."); return
    est = sum(EST_MINUTES.get(p.name[:2], 3) for p in selected)
    print(f"Running {len(selected)} notebooks (about {est} minutes in the test environment):")
    for p in selected:
        print("  -", p.name)

    import pandas as pd
    log = []
    for p in selected:
        print(f"\n[{datetime.now():%H:%M:%S}] {p.name} ...", flush=True)
        status, duration, message = run_notebook(p, a.timeout)
        print(f"    {status} ({duration / 60:.1f} min){'  -> ' + message if message else ''}")
        log.append(dict(time=datetime.now().isoformat(timespec="seconds"), notebook=p.name,
                        status=status, minutes=round(duration / 60, 2), message=message,
                        python=platform.python_version(),
                        **{k: importlib.import_module(k).__version__ for k in REFERENCE_VERSIONS}))
    RESULTS.mkdir(exist_ok=True)
    f = RESULTS / "LOG_run_all.csv"
    df = pd.DataFrame(log)
    if f.exists():
        df = pd.concat([pd.read_csv(f), df], ignore_index=True)
    df.to_csv(f, index=False)
    n_failed = sum(r["status"] != "success" for r in log)
    print(f"\nDone: {len(log) - n_failed} succeeded, {n_failed} failed. Log: {f}")
    if n_failed:
        print("Open the *.FAILED.ipynb files to see the cell that raised the error.")


if __name__ == "__main__":
    main()
