#!/usr/bin/env python3
"""Measure past commits of main, for seeding the dashboard history.

For each day in the range this measures the last commit before 03:00 UTC (the
nightly schedule), using the *current* benchmark sources and that commit's
include/ directory. Results go to OUT/<date>-<sha10>/<compiler>.json; fold them
into the history with `aggregate.py --backfill --results OUT`.

    backfill.py --days 30 --compiler gcc=g++ --out-dir results

Run it in CI, on the same runner type as the nightly measurements, so the
seeded numbers are comparable with the later ones.
"""
import argparse, datetime, os, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent

ap = argparse.ArgumentParser()
ap.add_argument("--days", type=int, help="the N days ending yesterday (UTC)")
ap.add_argument("--since")
ap.add_argument("--until")
ap.add_argument("--ref", default="origin/main")
ap.add_argument("--compiler", required=True, metavar="NAME=CXX")
ap.add_argument("--std", default="20")
ap.add_argument("--repeats", type=int, default=3)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--min-free-gib", type=float, default=0,
                help="Linux only: wait until this much RAM is available")
a = ap.parse_args()

today = datetime.datetime.now(datetime.timezone.utc).date()
until = datetime.date.fromisoformat(a.until) if a.until else today - datetime.timedelta(days=1)
if a.days:
    since = until - datetime.timedelta(days=a.days - 1)
elif a.since:
    since = datetime.date.fromisoformat(a.since)
else:
    sys.exit("give --days or --since")
name, cxx = a.compiler.split("=", 1)


def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, text=True,
                          stdout=subprocess.PIPE).stdout.strip()


def free_gib():
    try:
        for l in open("/proc/meminfo"):
            if l.startswith("MemAvailable"):
                return int(l.split()[1]) / 2**20
    except OSError:
        pass
    return 1e9


failures, seen, day = 0, set(), since
while day <= until:
    when = f"{day.isoformat()}T03:00:00Z"
    day += datetime.timedelta(days=1)
    sha = git("rev-list", "-1", f"--before={when}", a.ref)
    if not sha or sha in seen:  # no commits yet, or none since the previous day
        continue
    seen.add(sha)
    print(f"=== {when} {sha[:10]} {git('log', '-1', '--format=%s', sha)}", flush=True)
    while free_gib() < a.min_free_gib:
        time.sleep(30)
    out = Path(a.out_dir) / f"{when[:10]}-{sha[:10]}"
    with tempfile.TemporaryDirectory() as tmp:
        tar = subprocess.run(["git", "-C", str(REPO), "archive", sha, "include"],
                             check=True, stdout=subprocess.PIPE).stdout
        subprocess.run(["tar", "-x", "-C", tmp], input=tar, check=True)
        r = subprocess.run([sys.executable, str(HERE / "measure.py"), "--compiler", name,
                            "--cxx", cxx, "--std", a.std, "--repeats", str(a.repeats),
                            "--include-dir", os.path.join(tmp, "include"),
                            "--out", str(out / f"{name}.json")])
        failures += r.returncode != 0  # keep going: an old commit may not build

print(f"{len(seen)} commits measured, {failures} with failures")
