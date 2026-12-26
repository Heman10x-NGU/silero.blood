#!/usr/bin/env python3
"""The silero.blood benchmark: one command for the full table.

usage: vendor/py/bin/python bench/run_bench.py [--allow-loaded] [--max-wait S]
       vendor/py/bin/python bench/run_bench.py --compare A.json B.json

Needs the release binaries (build/silero, build/warm, build/streams, build/probs) and the
downloads from tools/gate0.py fetch. Writes bench/results/bench-<time>.json and .md.

Rules that keep it honest:
- It refuses to run while the 1-minute load average is above 3 (it waits up to --max-wait
  seconds first). --allow-loaded runs anyway for smoke checks and marks the results invalid.
- Engines are interleaved (A, B, C, D, A, B, ...) so heat and background work hit all of them.
- Rival per-frame times include Python call overhead; the sequence row shows the engine with
  almost none, at 512 frames per call.
- For 16 streams each rival runs as one batch and as 16 sessions, and its best is reported.
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR = Path(os.environ.get("SILERO_VENDOR") or ROOT / "vendor")
BUILD = ROOT / "build"
RESULTS = ROOT / "bench" / "results"
MODEL = "v6.3"
MODELS = VENDOR / "models" / MODEL
WAV = VENDOR / "audio" / "en.wav"
PCM = VENDOR / "audio" / "en.pcm"
PY = sys.executable
RIVAL = ROOT / "bench" / "rival.py"
COLD_RUNS = 20
ENGINES = ["blood", "torch", "ort", "seq"]
NAMES = {
    "blood": "silero.blood",
    "torch": "PyTorch 2.5.1, .jit",
    "ort": "ONNX Runtime 1.32, streaming",
    "seq": "ONNX Runtime 1.32, official sequence model",
}


def load1():
    return os.getloadavg()[0]


def wait_for_quiet(max_wait, allow):
    t0 = time.time()
    while load1() > 3.0:
        if time.time() - t0 >= max_wait:
            if allow:
                print(f"WARNING: load {load1():.2f} > 3; running anyway (--allow-loaded): results are not valid")
                return False
            sys.exit(f"refusing to run: 1-minute load average {load1():.2f} > 3 after waiting {max_wait} s")
        print(f"load {load1():.2f} > 3, waiting...", flush=True)
        time.sleep(10)
    return True


def timed_child(cmd, stdin_path=None, env=None):
    """Run a child; return (wall seconds, peak RSS bytes, stdout). Peak RSS is the child's own."""
    fin = open(stdin_path, "rb") if stdin_path else subprocess.DEVNULL
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    out = p.stdout.read()
    err = p.stderr.read()
    _, status, ru = os.wait4(p.pid, 0)
    wall = time.perf_counter() - t0
    if stdin_path:
        fin.close()
    code = os.waitstatus_to_exitcode(status)
    if code != 0:
        sys.exit(f"{' '.join(map(str, cmd))} exited {code}: {err.decode(errors='replace')[:400]}")
    rss = ru.ru_maxrss if sys.platform == "darwin" else ru.ru_maxrss * 1024
    return wall, rss, out


def rival_cmd(engine, mode, threads=1):
    return [PY, "-I", str(RIVAL), engine, mode, str(MODELS), str(WAV), str(threads)]


def dir_size(p):
    p = Path(p)
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file() and not f.is_symlink())


def site_packages():
    import onnxruntime
    import torch
    return Path(torch.__file__).parent, Path(onnxruntime.__file__).parent


def footprint():
    torch_dir, ort_dir = site_packages()
    return {
        "blood": dir_size(BUILD / "silero"),
        "torch": dir_size(torch_dir) + dir_size(MODELS / "silero_vad.jit"),
        "ort": dir_size(ort_dir) + dir_size(MODELS / "silero_vad.onnx"),
        "seq": dir_size(ort_dir) + dir_size(MODELS / "silero_vad_16k_sequence.onnx"),
    }


def median(v):
    return statistics.median(v)


def run_all(args):
    for b in ("silero", "warm", "streams", "probs"):
        if not (BUILD / b).exists():
            sys.exit(f"build/{b} is missing: build the release binaries first (see tools/verify.sh)")
    # Each phase waits for a quiet machine first. The run is valid when every phase started at
    # load <= 3. (The multi-thread phase raises the load average itself, so it runs last.)
    phases = []

    def phase(name):
        q = wait_for_quiet(args.max_wait, args.allow_loaded)
        phases.append({"phase": name, "load_1m": round(load1(), 2), "quiet": q})
        print(f"{name} (load {load1():.2f})...", flush=True)

    cores = os.cpu_count()
    res = {e: {} for e in ENGINES}

    phase("footprint")
    for e, v in footprint().items():
        res[e]["footprint_bytes"] = v

    phase(f"cold: {COLD_RUNS} new processes per engine, interleaved")
    cold = {e: [] for e in ENGINES}
    rss_cold = {e: 0 for e in ENGINES}
    for _ in range(COLD_RUNS):
        for e in ENGINES:
            if e == "blood":
                w, rss, _ = timed_child([str(BUILD / "silero")], WAV)
            else:
                w, rss, _ = timed_child(rival_cmd(e, "cold"))
            cold[e].append(w)
            rss_cold[e] = max(rss_cold[e], rss)
    for e in ENGINES:
        res[e]["cold_best_s"] = min(cold[e])
        res[e]["cold_median_s"] = median(cold[e])
        res[e]["cold_runs_s"] = cold[e]
        res[e]["peak_rss_bytes"] = rss_cold[e]

    warm = {e: [] for e in ENGINES}
    for rnd in range(2):
        phase(f"warm round {rnd + 1} of 2: 20 timed passes + 18,750 timed frames per engine, interleaved")
        for e in ENGINES:
            if e == "blood":
                _, rss, out = timed_child([str(BUILD / "warm")], PCM)
            else:
                _, rss, out = timed_child(rival_cmd(e, "warm"))
            d = json.loads(out)
            warm[e].append(d)
            res[e]["peak_rss_bytes"] = max(res[e]["peak_rss_bytes"], rss)
    for e in ENGINES:
        runs = [r for d in warm[e] for r in d["runs_ns"]]
        res[e]["warm_best_ms"] = min(runs) / 1e6
        res[e]["warm_median_ms"] = median(runs) / 1e6
        last = warm[e][-1]
        frames = sum(d["latency_frames"] for d in warm[e])
        res[e]["latency_frames"] = frames
        for k in ("p50_ns", "p99_ns", "p999_ns", "max_ns"):
            if k in last:
                vals = [d[k] for d in warm[e]]
                res[e][k.replace("_ns", "_us")] = (max(vals) if k == "max_ns" else median(vals)) / 1e3
        if "mean_frame_ns" in last:
            res[e]["mean_frame_us"] = median([d["mean_frame_ns"] for d in warm[e]]) / 1e3
        else:
            res[e]["mean_frame_us"] = res[e]["warm_best_ms"] * 1e3 / 1875

    for t in (1, cores):
        phase(f"16 streams x 60 s at {t} thread{'s' if t > 1 else ''}")
        for e in ENGINES:
            if e == "blood":
                env = dict(os.environ, BLOOD_THREADS=str(t))
                _, _, out = timed_child([str(BUILD / "streams")], PCM, env)
                d = json.loads(out)
                d["layout"] = f"{d['threads']} pool threads"
            else:
                _, _, out = timed_child(rival_cmd(e, "streams", t))
                d = json.loads(out)
            res[e][f"streams16_t{t}_ms"] = d["best_ns"] / 1e6
            res[e][f"streams16_t{t}_layout"] = d["layout"]
            if "by_layout_ns" in d:
                res[e][f"streams16_t{t}_by_layout_ms"] = {k: v / 1e6 for k, v in d["by_layout_ns"].items()}

    print("parity check...", flush=True)
    chk = subprocess.run([PY, str(ROOT / "tools" / "gate0.py"), "check", "--bin", str(BUILD / "probs")],
                         capture_output=True, text=True)
    parity = [ln for ln in chk.stdout.splitlines() if ln.startswith(("worst", "NOTE", "PASS", "FAIL"))]

    import numpy
    import onnxruntime
    import torch
    meta = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "chip": subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        if sys.platform == "darwin" else platform.processor(),
        "cores": cores,
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "blood": subprocess.run(["blood", "--version"], capture_output=True, text=True).stdout.strip(),
        "python": platform.python_version(),
        "torch": torch.__version__, "onnxruntime": onnxruntime.__version__, "numpy": numpy.__version__,
        "model": MODEL,
        "model_sha256": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(MODELS.iterdir())
                         if f.suffix in (".onnx", ".jit")},
        "binary_sha256": hashlib.sha256((BUILD / "silero").read_bytes()).hexdigest(),
        "command": " ".join([Path(PY).name, "bench/run_bench.py"] + sys.argv[1:]),
        "phases": phases,
        "valid": all(ph["quiet"] and ph["load_1m"] <= 3.0 for ph in phases),
        "parity": parity,
    }
    out = {"meta": meta, "results": res}
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    jp = RESULTS / f"bench-{stamp}.json"
    jp.write_text(json.dumps(out, indent=2) + "\n")
    md = table(out)
    (RESULTS / f"bench-{stamp}.md").write_text(md)
    print(md)
    print(f"wrote {jp.relative_to(ROOT)} and .md")


def fmt_mb(b):
    return f"{b / 1e6:.1f} MB"


def table(out):
    m, r = out["meta"], out["results"]
    b = r["blood"]
    cols = ENGINES
    rows = [
        ("Warm 60 s, best", lambda e: f"{r[e]['warm_best_ms']:.1f} ms"),
        ("Warm 60 s, median", lambda e: f"{r[e]['warm_median_ms']:.1f} ms"),
        ("Speedup of silero.blood, warm best", lambda e: f"{r[e]['warm_best_ms'] / b['warm_best_ms']:.1f}x"),
        ("Whole cold process, best", lambda e: f"{r[e]['cold_best_s'] * 1e3:.0f} ms"),
        ("Whole cold process, median", lambda e: f"{r[e]['cold_median_s'] * 1e3:.0f} ms"),
        ("Speedup of silero.blood, cold best", lambda e: f"{r[e]['cold_best_s'] / b['cold_best_s']:.1f}x"),
        ("Mean time per 32 ms frame", lambda e: f"{r[e]['mean_frame_us']:.1f} µs"),
        ("Frame p50 / p99 / p99.9", lambda e: "n/a (512-frame calls)" if "p50_us" not in r[e] else
         f"{r[e]['p50_us']:.1f} / {r[e]['p99_us']:.1f} / {r[e]['p999_us']:.1f} µs"),
        ("Frame maximum", lambda e: "n/a" if "max_us" not in r[e] else f"{r[e]['max_us']:.0f} µs"),
        ("Peak memory (max RSS)", lambda e: fmt_mb(r[e]["peak_rss_bytes"])),
        ("Footprint (runtime + model)", lambda e: fmt_mb(r[e]["footprint_bytes"])),
        ("16 streams x 60 s, 1 thread", lambda e: f"{r[e]['streams16_t1_ms']:.0f} ms ({r[e]['streams16_t1_layout']})"),
        (f"16 streams x 60 s, {m['cores']} threads",
         lambda e: f"{r[e][f'streams16_t{m['cores']}_ms']:.0f} ms ({r[e][f'streams16_t{m['cores']}_layout']})"),
    ]
    s = [f"# silero.blood benchmark, {m['date']}", ""]
    if not m["valid"]:
        s += ["**NOT VALID: a phase started with the 1-minute load average above 3.**", ""]
    s += ["| Measured | " + " | ".join(NAMES[e] for e in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for label, f in rows:
        s.append(f"| {label} | " + " | ".join(f(e) for e in cols) + " |")
    s += [
        "",
        f"Machine: {m['chip']}, {m['cores']} cores, {m['os']}. {m['blood']}. Python {m['python']}, "
        f"torch {m['torch']}, onnxruntime {m['onnxruntime']}, numpy {m['numpy']}.",
        f"Model: Silero VAD {m['model']} for every engine. Audio: en.wav, 60 s, 1,875 frames of 512 samples.",
        "1-minute load average at the start of each phase (each phase waits for 3 or less): "
        + ", ".join(f"{ph['load_1m']:.2f}" for ph in m["phases"]) + ".",
        f"Command: `{m['command']}`.",
        "",
        "Notes:",
        "- Cold is a new process per run, wall time, the audio already in the disk cache. silero.blood runs "
        "the CLI (`silero < en.wav`: WAV parsing, the network and segments); the rivals import, load the "
        "model and compute the probabilities.",
        "- Warm is 20 passes in one process, twice, interleaved with the other engines.",
        "- Rival per-frame times include Python call overhead. The sequence model runs 512 frames per call, "
        "so it has no per-frame percentiles.",
        "- Peak memory is the child's ru_maxrss over its cold and warm runs.",
        "- 16 streams: each rival ran as one batch of 16 and as 16 sessions (sequential on 1 thread, Python "
        "threads otherwise); the best is shown with its layout.",
        "- Footprint: our binary; for rivals the installed torch or onnxruntime folder plus the model file "
        "(numpy and Python itself not counted).",
        "",
        "Parity check (tools/gate0.py check):",
        "",
    ]
    s += [f"    {ln}" for ln in m["parity"]]
    return "\n".join(s) + "\n"


def compare(a, b):
    A = json.loads(Path(a).read_text())["results"]
    B = json.loads(Path(b).read_text())["results"]
    keys = ["warm_best_ms", "warm_median_ms", "cold_best_s", "cold_median_s", "mean_frame_us",
            "streams16_t1_ms"]
    worst = 0.0
    print(f"{'engine':8s} {'metric':18s} {'run A':>10s} {'run B':>10s} {'diff':>7s}")
    for e in ENGINES:
        for k in keys:
            x, y = A[e][k], B[e][k]
            d = abs(x - y) / min(x, y)
            worst = max(worst, d)
            print(f"{e:8s} {k:18s} {x:10.3f} {y:10.3f} {d * 100:6.1f}%")
    print(f"largest difference: {worst * 100:.1f}% (target: within 5%)")
    return worst


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--allow-loaded", action="store_true", help="run above load 3 (smoke checks only)")
    ap.add_argument("--max-wait", type=int, default=300, help="seconds to wait for load <= 3")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if shutil.which("blood") is None:
        os.environ["PATH"] = f"{Path.home() / '.blood' / 'bin'}:{os.environ['PATH']}"
    run_all(args)


if __name__ == "__main__":
    main()
