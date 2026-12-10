#!/usr/bin/env python3
"""Fold per-compiler JSON files into the dashboard history.

    aggregate.py --results DIR --history data/history.json --sha SHA --run-id ID
    aggregate.py --results DIR --history data/history.json --backfill
"""
import argparse, datetime, json, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True, help="directory searched for *.json")
ap.add_argument("--history", required=True)
ap.add_argument("--sha", default="")
ap.add_argument("--run-id", default="")
ap.add_argument("--backfill", action="store_true",
                help="--results holds one <date>-<sha10> subdirectory per past commit")
ap.add_argument("--run-url", default="")
ap.add_argument("--date", help="ISO-8601 UTC timestamp (default: now)")
ap.add_argument("--note", default="", help="free-form provenance, e.g. a local backfill")
a = ap.parse_args()

hist_path = Path(a.history)
history = json.loads(hist_path.read_text()) if hist_path.exists() else []

def load(results):
    compilers = {}
    for f in sorted(Path(results).glob("*.json")):
        d = json.loads(f.read_text())
        compilers[d["compiler"]] = {
            "version": d["version"], "std": d["std"], "os": d["os"],
            **({"cpu": d["cpu"]} if "cpu" in d else {}),
            "results": {r["tu"]: {k: v for k, v in r.items() if k not in ("tu", "log")}
                        for r in d["results"]},
        }
    return compilers


def add(date, sha, run_id, run_url, compilers, note=""):
    global history
    history = [r for r in history if r.get("run_id") != run_id]  # re-runs replace
    history.append({"date": date, "sha": sha, "run_id": run_id, "run_url": run_url,
                    "compilers": compilers, **({"note": note} if note else {})})


if a.backfill:
    # One subdirectory per past commit, named <date>-<sha10> (see backfill.py).
    # Artifacts from several compilers have been merged into the same directories.
    for d in sorted(p for p in Path(a.results).iterdir() if p.is_dir()):
        date, _, sha = d.name.rpartition("-")
        compilers = load(d)
        if compilers:
            add(f"{date}T03:00:00Z", sha, f"backfill-{sha}", a.run_url, compilers,
                "backfilled in CI from this commit")
else:
    compilers = load(a.results)
    if not compilers:
        sys.exit("no results found; nothing to publish")
    add(a.date or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        a.sha, a.run_id, a.run_url, compilers, a.note)

history.sort(key=lambda r: r["date"])
hist_path.parent.mkdir(parents=True, exist_ok=True)
hist_path.write_text(json.dumps(history, separators=(",", ":")))
print(f"{len(history)} runs in the history")
