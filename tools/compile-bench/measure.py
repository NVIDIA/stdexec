#!/usr/bin/env python3
"""Measure compile time, peak memory, and object size for the benchmark TUs.

    measure.py --compiler gcc --cxx g++ --out results/gcc.json

Only the standard library is needed on Linux; on Windows `psutil` is used to
sample the memory of the compiler's process tree.
"""
import argparse, json, os, platform, subprocess, statistics, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
SRC = HERE / "sources"

CPU_TUS = ["include_only", "pipeline", "deep_chain", "task"]
CUDA_TUS = ["nvexec_pipeline"]


def profile(kind, cxx, std, inc):
    """Return (compile-command builder, translation units, version command)."""
    def gnu(src, obj):
        return [cxx, f"-std=c++{std}", "-O2", f"-I{inc}", "-c", src, "-o", obj]

    def clang(src, obj):
        return [cxx, f"-std=c++{std}", "-stdlib=libc++", "-O2", f"-I{inc}", "-c", src, "-o", obj]

    def msvc(src, obj):
        return [cxx, "/nologo", f"/std:c++{std}", "/O2", "/EHsc", "/permissive-",
                "/Zc:__cplusplus", "/Zc:preprocessor", "/Zc:externConstexpr", "/bigobj",
                f"/I{inc}", "/c", src, f"/Fo{obj}"]

    def nvcc(src, obj):
        return [cxx, f"-std=c++{std}", "-O2", "-x", "cu", "--expt-relaxed-constexpr",
                "--extended-lambda", "-arch=sm_80", f"-I{inc}", "-c", src, "-o", obj]

    def nvcxx(src, obj):
        return [cxx, f"-std=c++{std}", "-O2", "-stdpar=gpu", "-gpu=cc80,mem:separate",
                f"-I{inc}", "-c", src, "-o", obj]

    return {
        "gcc": (gnu, CPU_TUS, [cxx, "--version"]),
        "clang": (clang, CPU_TUS, [cxx, "--version"]),
        "msvc": (msvc, CPU_TUS, [cxx]),  # cl prints its banner to stderr
        "nvcc": (nvcc, CPU_TUS + CUDA_TUS, [cxx, "--version"]),
        # nvc++ has no coroutine support, so exec::task cannot be compiled.
        "nvc++": (nvcxx, [t for t in CPU_TUS if t != "task"] + CUDA_TUS, [cxx, "--version"]),
    }[kind]


def version(cmd, kind):
    p = subprocess.run(cmd, capture_output=True, text=True)
    lines = [l.strip() for l in (p.stdout + p.stderr).splitlines() if l.strip()]
    if kind == "nvcc":      # the last line names the release
        return lines[-2] if len(lines) > 1 else lines[-1]
    if kind == "nvc++":     # the first line is blank-trimmed; the banner is next
        return lines[0]
    return lines[0]


def run_once(cmd):
    """Run `cmd`; return (seconds, peak memory in bytes, returncode, output)."""
    if platform.system() == "Windows":
        import psutil
        t0 = time.perf_counter()
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        proc, peak = psutil.Process(p.pid), 0
        # Sample the whole process tree: the compiler driver may spawn the
        # front end, back end, and linker as separate processes.
        import threading
        chunks = []
        t = threading.Thread(target=lambda: chunks.append(p.stdout.read()))
        t.start()
        while p.poll() is None:
            try:
                procs = [proc] + proc.children(recursive=True)
                peak = max(peak, sum(q.memory_info().rss for q in procs if q.is_running()))
            except psutil.Error:
                pass
            time.sleep(0.02)
        t.join()
        return time.perf_counter() - t0, peak, p.returncode, "".join(chunks)
    raise RuntimeError('run_once is Windows-only; use measure_linux')


def measure_linux(cmd):
    """Run `cmd` in a fresh interpreter so RUSAGE_CHILDREN covers only it."""
    code = (
        "import json,resource,subprocess,sys,time;"
        "t=time.perf_counter();"
        "r=subprocess.run(json.loads(sys.argv[1]),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);"
        "dt=time.perf_counter()-t;"
        "print(json.dumps([dt,resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss*1024,r.returncode,r.stdout[-4000:]]))"
    )
    p = subprocess.run([sys.executable, "-I", "-c", code, json.dumps(cmd)],
                       stdout=subprocess.PIPE, text=True, check=True)
    dt, peak, rc, out = json.loads(p.stdout)
    return dt, peak, rc, out


def cpu_model():
    """The CPU's marketing name: runners of one type can land on different hardware."""
    try:
        if platform.system() == "Linux":
            for l in open("/proc/cpuinfo"):
                if l.lower().startswith("model name"):
                    return l.split(":", 1)[1].strip()
        elif platform.system() == "Windows":
            return os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", required=True, choices=["gcc", "clang", "msvc", "nvcc", "nvc++"])
    ap.add_argument("--cxx", required=True, help="compiler executable")
    ap.add_argument("--std", default="20")
    ap.add_argument("--include-dir", default=str(REPO / "include"),
                    help="stdexec include directory to measure (default: this checkout)")
    ap.add_argument("--repeats", type=int, default=5,
                    help="compilations per TU; the dashboard draws a +-2 sigma band from 5 or more")
    ap.add_argument("--only", nargs="*", help="restrict to these TUs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    build, tus, vcmd = profile(a.compiler, a.cxx, a.std, a.include_dir)
    if a.only:
        tus = [t for t in tus if t in a.only]
    ver = version(vcmd, a.compiler)
    print(f"{a.compiler}: {ver}", flush=True)

    results, failed = [], False
    with tempfile.TemporaryDirectory() as tmp:
        for tu in tus:
            obj = os.path.join(tmp, tu + (".obj" if a.compiler == "msvc" else ".o"))
            cmd = build(str(SRC / f"{tu}.cpp"), obj)
            times, mems = [], []
            rec = {"tu": tu, "status": "ok"}
            for _ in range(a.repeats):
                if os.path.exists(obj):
                    os.remove(obj)
                dt, peak, rc, out = (run_once(cmd) if platform.system() == "Windows"
                                     else measure_linux(cmd))
                if rc != 0 or not os.path.exists(obj):
                    rec.update(status="fail", log=out[-2000:])
                    failed = True
                    break
                times.append(dt)
                mems.append(peak)
            if rec["status"] == "ok":
                rec.update(time_s=round(statistics.median(times), 3),
                           time_min_s=round(min(times), 3),
                           time_n=len(times),
                           time_sd_s=round(statistics.stdev(times), 4) if len(times) > 1 else 0,
                           peak_mem_bytes=int(max(mems)),
                           obj_bytes=os.path.getsize(obj))
                print(f"  {tu:16} {rec['time_s']:7.2f} s  {rec['peak_mem_bytes']/2**20:7.0f} MiB"
                      f"  {rec['obj_bytes']/1024:8.0f} KiB", flush=True)
            else:
                print(f"  {tu:16} FAILED\n{rec['log']}", flush=True)
            results.append(rec)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "compiler": a.compiler, "version": ver, "std": a.std,
        "os": platform.platform(), "cpu": cpu_model(), "cpus": os.cpu_count(), "results": results,
    }, indent=1))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
