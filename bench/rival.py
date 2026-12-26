"""One official engine in one benchmark mode, run as a child process of run_bench.py.

usage: rival.py ENGINE MODE MODELS_DIR AUDIO_WAV [THREADS]
  ENGINE  torch | ort | seq
  MODE    cold     one pass over the audio, then exit (the parent times the whole process)
          warm     20 timed passes and 10 passes with a clock around every call; prints JSON
          streams  16 streams of the audio, best of batch and separate sessions; prints JSON

Each engine runs in its best setup: torch 2.5.1 with the .jit model, ONNX Runtime with the
streaming .onnx model and numpy only (no torch import), and ONNX Runtime with the official
sequence model at 512 frames per call. Rival per-frame times include Python call overhead.
"""
import sys
import time

T0 = time.perf_counter()
import json  # noqa: E402
import threading  # noqa: E402
import wave  # noqa: E402

import numpy as np  # noqa: E402

engine, mode, models, wav = sys.argv[1:5]
threads = int(sys.argv[5]) if len(sys.argv) > 5 else 1
with wave.open(wav) as f:
    x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32) / 32768
x = np.concatenate([x, np.zeros(-len(x) % 512, np.float32)])
FRAMES = len(x) // 512
REPS = 5  # best of 5 for each 16-stream layout


def make(intra=1):
    """A runner: run(xb, lat=None) for a batch xb of shape [B, samples]; returns the last probs."""
    if engine == "torch":
        import torch
        torch.set_num_threads(intra)
        m = torch.jit.load(f"{models}/silero_vad.jit")
        m.eval()

        def run(xb, lat=None):
            m.reset_states()
            t = torch.from_numpy(xb)
            p = None
            with torch.no_grad():
                for i in range(0, xb.shape[1], 512):
                    a = time.perf_counter_ns()
                    p = m(t[:, i:i + 512] if xb.shape[0] > 1 else t[0, i:i + 512], 16000)
                    if lat is not None:
                        lat.append(time.perf_counter_ns() - a)
            return p
        return run
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = intra
    o.inter_op_num_threads = 1
    if engine == "seq":
        s = ort.InferenceSession(f"{models}/silero_vad_16k_sequence.onnx", o, providers=["CPUExecutionProvider"])

        def run(xb, lat=None):
            if xb.shape[0] != 1:
                raise ValueError("the sequence model runs one stream per call")
            fr = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.zeros(64, np.float32), xb[0]]), 576)[::512].copy()
            h = c = np.zeros((1, 1, 128), np.float32)
            p = None
            for i in range(0, len(fr), 512):
                a = time.perf_counter_ns()
                p, h, c = s.run(["speech_probs", "hn", "cn"], {"input": fr[i:i + 512], "h": h, "c": c})
                if lat is not None:
                    lat.append((time.perf_counter_ns() - a, len(fr[i:i + 512])))
            return p
        return run
    s = ort.InferenceSession(f"{models}/silero_vad.onnx", o, providers=["CPUExecutionProvider"])
    sr = np.array(16000, dtype=np.int64)

    def run(xb, lat=None):
        B = xb.shape[0]
        pad = np.concatenate([np.zeros((B, 64), np.float32), xb], 1)
        st = np.zeros((2, B, 128), np.float32)
        p = None
        for i in range(0, xb.shape[1], 512):
            a = time.perf_counter_ns()
            p, st = s.run(None, {"input": pad[:, i:i + 576], "state": st, "sr": sr})
            if lat is not None:
                lat.append(time.perf_counter_ns() - a)
        return p
    return run


def peak_rss():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r if sys.platform == "darwin" else r * 1024


if mode == "cold":
    make()(x[None])
    sys.exit(0)

if mode == "warm":
    run = make()
    run(x[None])
    first = time.perf_counter() - T0
    runs = []
    for _ in range(20):
        a = time.perf_counter_ns()
        run(x[None])
        runs.append(time.perf_counter_ns() - a)
    lat = []
    for _ in range(10):
        run(x[None], lat)
    out = {"runs_ns": runs, "first_pass_s": first, "peak_rss": peak_rss()}
    if engine == "seq":
        calls = np.array([t for t, _ in lat], np.float64)
        n = sum(k for _, k in lat)
        out.update(latency_frames=n, mean_frame_ns=float(calls.sum() / n), call_frames=512)
    else:
        L = np.array(lat, np.float64)
        out.update(latency_frames=len(L), p50_ns=float(np.percentile(L, 50)), p99_ns=float(np.percentile(L, 99)),
                   p999_ns=float(np.percentile(L, 99.9)), max_ns=float(L.max()), mean_frame_ns=float(L.mean()))
    print(json.dumps(out))
    sys.exit(0)

if mode == "streams":
    # 16 streams of the same audio, best of REPS. Layout "batch": one call carries all 16 (not possible for the
    # sequence model). Layout "sessions": 16 independent runners, one after another on 1 thread,
    # or on `threads` Python threads (ONNX Runtime and torch release the GIL inside kernels).
    xb = np.repeat(x[None], 16, 0)
    best = {}
    layouts = ["sessions"] if engine == "seq" else ["batch", "sessions"]
    for layout in layouts:
        if layout == "batch":
            run = make(threads)
            run(xb)
            ts = []
            for _ in range(REPS):
                a = time.perf_counter_ns()
                run(xb)
                ts.append(time.perf_counter_ns() - a)
        else:
            runners = [make(1) for _ in range(16)]
            for r in runners:
                r(x[None, :512 * 4])
            ts = []
            for _ in range(REPS):
                a = time.perf_counter_ns()
                if threads == 1:
                    for r in runners:
                        r(x[None])
                else:
                    work = list(range(16))
                    lock = threading.Lock()

                    def worker():
                        while True:
                            with lock:
                                if not work:
                                    return
                                k = work.pop()
                            runners[k](x[None])
                    th = [threading.Thread(target=worker) for _ in range(min(threads, 16))]
                    for t in th:
                        t.start()
                    for t in th:
                        t.join()
                ts.append(time.perf_counter_ns() - a)
        best[layout] = min(ts)
    k = min(best, key=best.get)
    print(json.dumps({"best_ns": best[k], "layout": k, "by_layout_ns": best, "threads": threads}))
    sys.exit(0)

raise SystemExit(f"unknown mode {mode}")
