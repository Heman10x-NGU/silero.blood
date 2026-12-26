#!/usr/bin/env python3
"""Gate 0 for silero.blood: the offline proof.

Commands:
  fetch                  download the pinned wheels and audio, stop on any hash mismatch
  pack   [--model V]     write silero/src/weights.blood from the official 16 kHz graph
  golden [--model V]     write layer goldens for 3 frames and both engines' probabilities
  check  --bin B [--cli C] [--model V]
                         run a Blood binary against both official engines on 15 cases
  fuzz   --bin B [--n N] 10,000 random probability sequences against the official function
  inputs --cli C         bad inputs exit 2 with a useful message; odd good inputs match the official code

Run it with the pinned environment in tools/requirements.txt (Python 3.12).
Downloads go to vendor/ (or $SILERO_VENDOR) and never into git.
"""
import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import struct
import subprocess
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VENDOR = Path(os.environ.get("SILERO_VENDOR") or ROOT / "vendor")
WEIGHTS_OUT = ROOT / "silero" / "src" / "weights.blood"
GOLDENS_OUT = ROOT / "silero" / "src" / "goldens_tests.blood"
DEFAULT_MODEL = "v6.3"

WHEELS = {
    "v5.1.2": (
        "https://files.pythonhosted.org/packages/98/f7/5ae11d13fbb733cd3bfd7ff1c3a3902e6f55437df4b72307c1f168146268/silero_vad-5.1.2-py3-none-any.whl",
        "93b41953d7774b165407fda6b533c119c5803864e367d5034dc626c82cfdf661",
    ),
    "v6.3": (
        "https://files.pythonhosted.org/packages/45/e4/5b8e7edbd7dd64c56a5f2b6794cef3479a9cf6953cd369386a94e5a45f21/silero_vad-6.3-py3-none-any.whl",
        "4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90",
    ),
}
MODEL_FILES = {
    "v5.1.2": {
        "silero_vad.onnx": "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f",
        "silero_vad.jit": "85c48e1f0ecb604e5d2a268f3ccfb912d4f7e935acdc86af5a3fc5b0aea7b29a",
    },
    "v6.3": {
        "silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        "silero_vad.jit": "07b3e9d41c520f59db3ca3f38fb944eb87e641bc3108ba14254f062b3fd9b24a",
        "silero_vad_16k_sequence.onnx": "b8918bcf4e9e13870dd43a6eda22ab4faaa0afcb22b9c7cd6bc85900d30cffca",
    },
}
AUDIO = {
    "en": "89f17d9c94c4b31eb320f424628bcbc920abaddbee6e2760fd868bfb1d9a2e47",
    "ru": "129086dcc52430ec46a094c7629d0be54d07eba751f4e74a64f14cea3f31521b",
    "de": "ce66587c65c2a0d6bb63f0dd43837954b57bdc5a32f90f62ef3ebdca120966dd",
    "es": "625e0d6d5c422129755f576b8e6dcba9270b7032b1de4361294f9bc91895f404",
}
AUDIO_URL = "https://models.silero.ai/vad_models/{}.wav"

# The 15 tensors of the official 16 kHz branch, with their shapes (309,633 floats).
SHAPES = {
    "forward_basis_buffer": (258, 1, 256),
    "encoder.0.reparam_conv.weight": (128, 129, 3),
    "encoder.0.reparam_conv.bias": (128,),
    "encoder.1.reparam_conv.weight": (64, 128, 3),
    "encoder.1.reparam_conv.bias": (64,),
    "encoder.2.reparam_conv.weight": (64, 64, 3),
    "encoder.2.reparam_conv.bias": (64,),
    "encoder.3.reparam_conv.weight": (128, 64, 3),
    "encoder.3.reparam_conv.bias": (128,),
    "rnn.weight_ih": (512, 128),
    "rnn.weight_hh": (512, 128),
    "rnn.bias_ih": (512,),
    "rnn.bias_hh": (512,),
    "decoder.2.weight": (1, 128, 1),
    "decoder.2.bias": (1,),
}
TOTAL_FLOATS = 309_633
BAKED_BYTES = 892_420
DEAD_FLOATS = 20_480
STFT_FLOATS = 66_048


def die(msg):
    print(f"FAIL: {msg}", file=sys.stderr)
    sys.exit(1)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def model_dir(ver):
    return VENDOR / "models" / ver


def model_path(ver, name="silero_vad.onnx"):
    p = model_dir(ver) / name
    if not p.exists():
        die(f"{p} is missing: run `tools/gate0.py fetch` first")
    return p


def audio_path(name):
    p = VENDOR / "audio" / f"{name}.wav"
    if not p.exists():
        die(f"{p} is missing: run `tools/gate0.py fetch` first")
    return p


# ---------------------------------------------------------------- fetch

def download(url, dest, want):
    if dest.exists() and sha256(dest) == want:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "silero-blood-gate0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
    got = sha256(tmp)
    if got != want:
        tmp.unlink()
        die(f"hash mismatch for {url}: got {got}, want {want}")
    tmp.rename(dest)


def cmd_fetch(_args):
    for ver, (url, want) in WHEELS.items():
        whl = VENDOR / "wheels" / url.rsplit("/", 1)[1]
        download(url, whl, want)
        out = model_dir(ver)
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(whl) as z:
            for info in z.infolist():
                n = info.filename
                base = n.rsplit("/", 1)[-1]
                keep = base in MODEL_FILES[ver] and "/data/" in n
                keep |= n == "silero_vad/utils_vad.py"
                keep |= n.endswith("/LICENSE") or n.endswith(".dist-info/licenses/LICENSE")
                if keep:
                    (out / ("LICENSE" if base == "LICENSE" else base)).write_bytes(z.read(info))
        for name, want_h in MODEL_FILES[ver].items():
            got = sha256(out / name)
            if got != want_h:
                die(f"{ver} {name}: hash {got}, want {want_h}")
        print(f"ok {ver}: {', '.join(sorted(MODEL_FILES[ver]))}, utils_vad.py")
    for name, want in AUDIO.items():
        download(AUDIO_URL.format(name), VENDOR / "audio" / f"{name}.wav", want)
    x = read_wav_i16(audio_path("en"))
    x.astype("<i2").tofile(VENDOR / "audio" / "en.pcm")
    print(f"ok audio: {', '.join(AUDIO)}; en.pcm {x.size} samples")


def read_wav_i16(path):
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="int16")
    if sr != 16000 or x.ndim != 1:
        die(f"{path}: expected 16 kHz mono, got {sr} Hz shape {x.shape}")
    return x


# ---------------------------------------------------------------- the official graph

def load_onnx_16k(ver):
    """Return (model, branch_graph, tensors) for the 16 kHz branch of the official graph."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(model_path(ver)))
    branch = None
    for n in m.graph.node:
        if n.op_type == "If":
            for a in n.attribute:
                if a.name == "then_branch":
                    branch = a.g
    if branch is None:
        die(f"{ver}: no If node with a then_branch")
    raw = {}
    for i in branch.initializer:
        raw[i.name] = numpy_helper.to_array(i)
    for q in branch.node:
        if q.op_type == "Constant":
            for at in q.attribute:
                if at.name == "value":
                    raw[q.output[0]] = numpy_helper.to_array(at.t)
    out = {}
    for name, v in raw.items():
        if v.dtype != np.float32:
            continue
        if v.shape == (258, 1, 256):
            key = "forward_basis_buffer"
        else:
            key = next((s for s in SHAPES if name.endswith(s) or name.endswith(s.replace(".", "_"))), None)
            if key is None:
                continue
        if key in out:
            die(f"{ver}: tensor {key} found twice")
        out[key] = v
    missing = set(SHAPES) - set(out)
    if missing:
        die(f"{ver}: missing tensors {sorted(missing)}")
    return m, branch, out


def official_weights(ver):
    _, _, w = load_onnx_16k(ver)
    for k, shape in SHAPES.items():
        if w[k].shape != shape:
            die(f"{ver}: {k} has shape {w[k].shape}, want {shape}")
    n = sum(v.size for v in w.values())
    if n != TOTAL_FLOATS:
        die(f"{ver}: 16 kHz branch holds {n} floats, want {TOTAL_FLOATS}")
    return w


def hann():
    n = np.arange(256)
    return 0.5 - 0.5 * np.cos(2 * np.pi * n / 256)


def ort_session(path):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def frames_of(x_f32):
    """Pad the last partial frame with zeros, as get_speech_timestamps does."""
    n = len(x_f32)
    pad = (-n) % 512
    return np.concatenate([x_f32, np.zeros(pad, np.float32)]) if pad else x_f32


def run_ort(path_or_session, x_f32):
    s = ort_session(path_or_session) if isinstance(path_or_session, (str, Path)) else path_or_session
    x = frames_of(x_f32)
    st = np.zeros((2, 1, 128), np.float32)
    ctx = np.zeros(64, np.float32)
    sr = np.array(16000, dtype=np.int64)
    out = np.empty(len(x) // 512, np.float32)
    for f in range(len(out)):
        inp = np.concatenate([ctx, x[f * 512:(f + 1) * 512]])[None]
        p, st = s.run(None, {"input": inp, "state": st, "sr": sr})
        ctx = inp[0, -64:]
        out[f] = p[0, 0]
    return out


def load_jit(ver):
    import torch
    torch.set_num_threads(1)
    m = torch.jit.load(str(model_path(ver, "silero_vad.jit")))
    m.eval()
    return m


def run_jit(model, x_f32):
    import torch
    x = torch.from_numpy(frames_of(x_f32).copy())
    model.reset_states()
    out = np.empty(len(x) // 512, np.float32)
    with torch.no_grad():
        for f in range(len(out)):
            out[f] = model(x[f * 512:(f + 1) * 512], 16000).item()
    return out


def utils_vad(ver):
    """Import the official utils_vad.py of one version, without installing the wheel."""
    p = model_dir(ver) / "utils_vad.py"
    if not p.exists():
        die(f"{p} is missing: run `tools/gate0.py fetch` first")
    name = f"silero_utils_{ver.replace('.', '_')}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------- numpy reference

def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def ref_step(w, state, pcm, dt=np.float64, layers=None, zero_pad_conv=True):
    """One step of the official graph in numpy. state = (ctx[64], h[128], c[128])."""
    ctx, h, c = state
    B = w["forward_basis_buffer"][:, 0].astype(dt)
    x = np.concatenate([ctx, pcm]).astype(dt)
    p = np.concatenate([x, x[-2:-66:-1]])
    fr = np.stack([p[128 * t:128 * t + 256] for t in range(4)], 1)
    y = B @ fr
    S = np.sqrt(y[:129] ** 2 + y[129:] ** 2)

    def conv(v, i, stride):
        W = w[f"encoder.{i}.reparam_conv.weight"].astype(dt)
        b = w[f"encoder.{i}.reparam_conv.bias"].astype(dt)
        C, T = v.shape
        vp = np.pad(v, ((0, 0), (1, 1))) if zero_pad_conv else None
        outs = []
        for t in range(0, T, stride):
            a = b.copy()
            for k in range(3):
                if zero_pad_conv:
                    a = a + W[:, :, k] @ vp[:, t + k]
                else:
                    j = t + k - 1
                    if 0 <= j < T:
                        a = a + W[:, :, k] @ v[:, j]
            outs.append(np.maximum(a, 0))
        return np.stack(outs, 1)

    y1 = conv(S, 0, 1)
    y2 = conv(y1, 1, 2)
    y3 = conv(y2, 2, 2)
    e = conv(y3, 3, 1)[:, 0]
    ih, hh, bi, bh = (w["rnn." + k].astype(dt) for k in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
    g = (ih @ e + bi) + (hh @ h + bh)
    gi, gf, gc, go = np.split(g, 4)
    c2 = sig(gf) * c + sig(gi) * np.tanh(gc)
    h2 = sig(go) * np.tanh(c2)
    dw = w["decoder.2.weight"][0, :, 0].astype(dt)
    db = w["decoder.2.bias"][0].astype(dt)
    out = sig(dw @ np.maximum(h2, 0) + db)
    if layers is not None:
        layers.update(S=S, y1=y1, y2=y2, y3=y3[:, 0], e=e, g=g, c=c2, h=h2, out=np.array([out]))
    return (x[-64:], h2, c2), out


def ref_run(w, x_f32, dt=np.float64, zero_pad_conv=True, keep=()):
    x = frames_of(x_f32)
    st = (np.zeros(64, dt), np.zeros(128, dt), np.zeros(128, dt))
    out = np.empty(len(x) // 512)
    snaps = {}
    for f in range(len(out)):
        pcm = x[f * 512:(f + 1) * 512].astype(dt)
        if f in keep:
            L = {}
            snaps[f] = {"ctx": st[0].copy(), "h": st[1].copy(), "c": st[2].copy(), "pcm": pcm.copy(), "L": L}
            st, out[f] = ref_step(w, st, pcm, dt, L, zero_pad_conv)
        else:
            st, out[f] = ref_step(w, st, pcm, dt, None, zero_pad_conv)
    return out, snaps


# ---------------------------------------------------------------- pack

def pan(M, R):
    """M is [out, in, taps]; panels of R output rows laid out as [out/R][in][taps][R]."""
    o, i, k = M.shape
    return M.reshape(o // R, R, i, k).transpose(0, 2, 3, 1)


def unpan(P, R):
    n, i, k, r = P.shape
    return P.transpose(0, 3, 1, 2).reshape(n * r, i, k)


def packed_tensors(w):
    W = [w[f"encoder.{i}.reparam_conv.weight"] for i in range(4)]
    b = [w[f"encoder.{i}.reparam_conv.bias"] for i in range(4)]
    return {
        "C1": pan(W[0], 16),
        "C2": pan(W[1], 32),
        "C3": pan(W[2][:, :, 1:], 64),
        "C4": pan(W[3][:, :, 1:2], 64),
        "LS": pan(np.stack([w["rnn.weight_ih"], w["rnn.weight_hh"]], 2), 64),
        "B1": b[0], "B2": b[1], "B3": b[2], "B4": b[3],
        "BI": w["rnn.bias_ih"], "BH": w["rnn.bias_hh"],
        "DW": w["decoder.2.weight"].ravel(), "DB": w["decoder.2.bias"].ravel(),
    }


def tables():
    """Hann window, 128-point FFT twiddles and real-FFT twiddles, computed in f64, stored as f32."""
    tw = np.empty(256)
    k = np.arange(128)
    tw[0::2] = np.cos(2 * np.pi * k / 128)
    tw[1::2] = -np.sin(2 * np.pi * k / 128)
    rt = np.empty(258)
    k = np.arange(129)
    rt[0::2] = np.cos(2 * np.pi * k / 256)
    rt[1::2] = -np.sin(2 * np.pi * k / 256)
    return {"HANN": hann().astype(np.float32), "TW": tw.astype(np.float32), "RT": rt.astype(np.float32)}


def f32_lit(v):
    s = np.format_float_positional(np.float32(v), unique=True, trim="0")
    if np.float32(float(s)) != np.float32(v):
        die(f"literal {s} does not read back as {v!r}")
    return s


def f32_array_src(name, a, pub=True):
    body = ",\n".join("    " + f32_lit(v) for v in a)
    return f"{'pub ' if pub else 'priv '}const {name}: [f32; {len(a)}] = [\n{body},\n]\n"


def dead_weights_check(ver, w, x_f32):
    """Replace the 20,480 dead taps with garbage in the official graph: the output must not change."""
    import onnx
    from onnx import numpy_helper

    m, branch, _ = load_onnx_16k(ver)
    rng = np.random.default_rng(7)
    changed = 0
    # v6.3 stores weights as initializers, v5.1.2 as Constant nodes: patch whichever holds them.
    holders = [(i, i.name) for i in branch.initializer]
    holders += [(at.t, q.output[0]) for q in branch.node if q.op_type == "Constant"
                for at in q.attribute if at.name == "value"]
    for tensor, name in holders:
        for key, taps in (("encoder.2.reparam_conv.weight", [0]), ("encoder.3.reparam_conv.weight", [0, 2])):
            if name.endswith(key):
                a = numpy_helper.to_array(tensor).copy()
                for t in taps:
                    a[:, :, t] = rng.normal(0, 100, a[:, :, t].shape).astype(np.float32)
                    changed += a[:, :, t].size
                tensor.CopyFrom(numpy_helper.from_array(a, tensor.name))
    if changed != DEAD_FLOATS:
        die(f"dead-weight probe touched {changed} floats, want {DEAD_FLOATS}")
    buf = m.SerializeToString()
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    o.inter_op_num_threads = 1
    garbage = run_ort(ort.InferenceSession(buf, o, providers=["CPUExecutionProvider"]), x_f32)
    clean = run_ort(model_path(ver), x_f32)
    if not np.array_equal(garbage, clean):
        die(f"dead weights changed the official output: max diff {np.abs(garbage - clean).max()}")
    # The reduced convolution (no zero padding, taps that touch padding skipped) never reads them.
    wn = dict(w)
    for key, taps in (("encoder.2.reparam_conv.weight", [0]), ("encoder.3.reparam_conv.weight", [0, 2])):
        a = wn[key].copy()
        for t in taps:
            a[:, :, t] = np.nan
        wn[key] = a
    short = x_f32[: 200 * 512]
    full, _ = ref_run(w, short)
    reduced, _ = ref_run(wn, short, zero_pad_conv=False)
    if not np.isfinite(reduced).all() or np.abs(full - reduced).max() > 1e-12:
        die("reduced convolution reads a dead weight")
    return changed


def parse_weights_file(path):
    src = path.read_text()
    blobs = {}
    for m in re.finditer(r'pub const (\w+): \[u8; (\d+)\] = b"((?:\\x[0-9a-f]{2})*)"', src):
        hexs = m.group(3).replace("\\x", "")
        b = bytes.fromhex(hexs)
        if len(b) != int(m.group(2)):
            die(f"{m.group(1)}: declared {m.group(2)} bytes, found {len(b)}")
        blobs[m.group(1)] = b
    arrays = {}
    for m in re.finditer(r"pub const (\w+): \[f32; (\d+)\] = \[\n(.*?)\]\n", src, re.S):
        vals = [float(s) for s in m.group(3).replace(",", " ").split()]
        if len(vals) != int(m.group(2)):
            die(f"{m.group(1)}: declared {m.group(2)} floats, found {len(vals)}")
        arrays[m.group(1)] = np.array(vals, np.float32)
    ver = re.search(r'pub const MODEL_VERSION: str = "([^"]+)"', src)
    return blobs, arrays, ver.group(1) if ver else None


def cmd_pack(args):
    ver = args.model
    w = official_weights(ver)
    print(f"ok {ver}: 16 kHz branch holds {TOTAL_FLOATS} floats in {len(SHAPES)} tensors with the expected shapes")

    B = w["forward_basis_buffer"][:, 0].astype(np.float64)
    n = np.arange(256)
    k = np.arange(129)[:, None]
    re_ = hann() * np.cos(2 * np.pi * k * n / 256)
    im_ = -hann() * np.sin(2 * np.pi * k * n / 256)
    err = max(np.abs(B[:129] - re_).max(), np.abs(B[129:] - im_).max())
    if err > 1e-7:
        die(f"STFT table differs from hann * DFT by {err}")
    print(f"ok STFT table ({STFT_FLOATS} floats) matches hann * DFT256 within {err:.2e} (limit 1e-7)")

    x = read_wav_i16(audio_path("en")).astype(np.float32) / 32768
    dead = dead_weights_check(ver, w, x)
    print(f"ok {dead} dead weights: garbage in them leaves the official output bit-identical on en.wav, "
          f"and NaN in them leaves the reduced convolution finite and exact")

    T = packed_tensors(w)
    out = [
        "namespace silero\n",
        "// Generated by tools/gate0.py pack. Do not edit.",
        f"// Silero VAD {ver}, 16 kHz network, FP32 little-endian, unmodified values (MIT, see THIRD_PARTY.md).",
        "// Panel layouts are defined in packed_tensors() in tools/gate0.py.\n",
        f'pub const MODEL_VERSION: str = "{ver}"\n',
    ]
    total = 0
    packed = {}
    for name, v in T.items():
        raw = np.ascontiguousarray(v).astype("<f4").tobytes()
        packed[name] = raw
        total += len(raw)
        out.append(f'pub const {name}: [u8; {len(raw)}] = b"{"".join(f"\\x{c:02x}" for c in raw)}"\n')
    if total != BAKED_BYTES:
        die(f"baked {total} bytes, want {BAKED_BYTES}")
    tab = tables()
    for name, a in tab.items():
        out.append(f32_array_src(name, a))
    dest = Path(args.out) if args.out else WEIGHTS_OUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(out))

    blobs, arrays, got_ver = parse_weights_file(dest)
    if got_ver != ver:
        die(f"MODEL_VERSION reads back as {got_ver}")
    if set(blobs) != set(packed) or any(blobs[k] != packed[k] for k in packed):
        die("bytes parsed back from weights.blood differ from the packed tensors")
    back = {k: np.frombuffer(b, "<f4") for k, b in blobs.items()}
    W = [w[f"encoder.{i}.reparam_conv.weight"] for i in range(4)]
    checks = {
        "C1": (unpan(back["C1"].reshape(8, 129, 3, 16), 16), W[0]),
        "C2": (unpan(back["C2"].reshape(2, 128, 3, 32), 32), W[1]),
        "C3": (unpan(back["C3"].reshape(1, 64, 2, 64), 64), W[2][:, :, 1:]),
        "C4": (unpan(back["C4"].reshape(2, 64, 1, 64), 64), W[3][:, :, 1:2]),
        "LS": (unpan(back["LS"].reshape(8, 128, 2, 64), 64), np.stack([w["rnn.weight_ih"], w["rnn.weight_hh"]], 2)),
        "B1": (back["B1"], w["encoder.0.reparam_conv.bias"]),
        "B2": (back["B2"], w["encoder.1.reparam_conv.bias"]),
        "B3": (back["B3"], w["encoder.2.reparam_conv.bias"]),
        "B4": (back["B4"], w["encoder.3.reparam_conv.bias"]),
        "BI": (back["BI"], w["rnn.bias_ih"]),
        "BH": (back["BH"], w["rnn.bias_hh"]),
        "DW": (back["DW"], w["decoder.2.weight"].ravel()),
        "DB": (back["DB"], w["decoder.2.bias"].ravel()),
    }
    floats = 0
    for name, (got, want) in checks.items():
        if got.shape != want.shape or got.tobytes() != np.ascontiguousarray(want).astype("<f4").tobytes():
            die(f"{name}: bytes in weights.blood do not equal the source tensor")
        floats += want.size
    for name, a in tab.items():
        if not np.array_equal(arrays.get(name), a):
            die(f"table {name} does not read back exactly")
    if floats + DEAD_FLOATS + STFT_FLOATS != TOTAL_FLOATS:
        die(f"live {floats} + dead {DEAD_FLOATS} + STFT {STFT_FLOATS} != {TOTAL_FLOATS}")
    print(f"ok weights.blood reads back bit for bit: {floats} live floats, {total} bytes "
          f"(+ {DEAD_FLOATS} dead + {STFT_FLOATS} STFT = {TOTAL_FLOATS})")
    print(f"ok wrote {dest.relative_to(ROOT) if dest.is_relative_to(ROOT) else dest} ({dest.stat().st_size} bytes of source)")


# ---------------------------------------------------------------- golden

GOLDEN_FRAMES = (0, 100, 1000)


def cmd_golden(args):
    ver = args.model
    w = official_weights(ver)
    x = read_wav_i16(audio_path("en")).astype(np.float32) / 32768
    ref, snaps = ref_run(w, x, keep=GOLDEN_FRAMES)
    ort_p = run_ort(model_path(ver), x)
    jit_p = run_jit(load_jit(ver), x)
    d_ort = np.abs(ref - ort_p).max()
    d_jit = np.abs(ref - jit_p).max()
    if len(ort_p) != 1875:
        die(f"en.wav gave {len(ort_p)} frames, want 1875")
    if d_ort > 1e-5 or d_jit > 1e-5:
        die(f"numpy f64 reference is off: {d_ort} vs ORT, {d_jit} vs JIT")
    gdir = VENDOR / "golden"
    gdir.mkdir(parents=True, exist_ok=True)
    np.save(gdir / f"{ver}_ort.npy", ort_p)
    np.save(gdir / f"{ver}_jit.npy", jit_p)
    print(f"ok {ver} en.wav: 1875 probabilities from ORT and JIT saved in {gdir}")
    print(f"   f64 reference vs ORT {d_ort:.2e}, vs JIT {d_jit:.2e}; ORT vs JIT {np.abs(ort_p - jit_p).max():.2e}")

    lines = [
        "namespace silero\n",
        "// Generated by tools/gate0.py golden. Do not edit.",
        f"// Layer outputs of the official Silero VAD {ver} graph (numpy f64) for frames {GOLDEN_FRAMES} of en.wav.\n",
    ]
    order = ("S", "y1", "y2", "y3", "e", "g", "c", "h", "out")
    for f, s in snaps.items():
        L = s["L"]
        data = {
            "CTX": s["ctx"], "H": s["h"], "C": s["c"], "PCM": s["pcm"],
            # S is [129 freq][4 time], y1 is stored [4 time][128], y2 [2 time][64].
            "S": L["S"].reshape(-1), "Y1": L["y1"].T.reshape(-1), "Y2": L["y2"].T.reshape(-1),
            "Y3": L["y3"], "E": L["e"], "G": L["g"], "CN": L["c"], "HN": L["h"], "OUT": L["out"],
        }
        for k, v in data.items():
            lines.append(f32_array_src(f"G{f}_{k}", np.asarray(v, np.float64).astype(np.float32), pub=False))
        lines.append(
            f'test "golden frame {f} of en.wav matches every layer" {{\n'
            f"    check_golden_frame(G{f}_CTX, G{f}_H, G{f}_C, G{f}_PCM, G{f}_S, G{f}_Y1, G{f}_Y2, "
            f"G{f}_Y3, G{f}_E, G{f}_G, G{f}_CN, G{f}_HN, G{f}_OUT)\n}}\n"
        )
    GOLDENS_OUT.write_text("\n".join(lines))
    print(f"ok wrote {GOLDENS_OUT.relative_to(ROOT)}: layers {', '.join(order)} for frames {GOLDEN_FRAMES}")


# ---------------------------------------------------------------- check

def corpus():
    rng = np.random.default_rng(0)
    N = 16000 * 12
    t = np.arange(N) / 16000
    en = read_wav_i16(audio_path("en"))
    c = {name: read_wav_i16(audio_path(name)) for name in ("en", "ru", "de", "es")}
    c.update({
        "zeros": np.zeros(N),
        "one_lsb_noise": rng.integers(-1, 2, N),
        "white_full": rng.integers(-32768, 32768, N),
        "square_440_full": np.where(np.sin(2 * np.pi * 440 * t) >= 0, 32767, -32768),
        "dc_full": np.full(N, 32767),
        "nyquist": np.where(np.arange(N) % 2, 32767, -32768),
        "impulses": np.where(np.arange(N) % 4000 == 0, 32767, 0),
        "chirp": np.round(32000 * np.sin(2 * np.pi * (50 + 600 * t) * t)),
        "en_x30_clipped": np.clip(en[:N].astype(np.int64) * 30, -32768, 32767),
        "en_div200": np.round(en[:N] / 200),
        "en_plus_noise": np.clip(np.round(en[:N] + rng.normal(0, 1500, N)), -32768, 32767),
    })
    return {k: np.asarray(v).astype("<i2") for k, v in c.items()}


def wav_bytes(x_i16, sr=16000, channels=1):
    data = np.asarray(x_i16, "<i2").tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVE"
    hdr += b"fmt " + struct.pack("<IHHIIHH", 16, 1, channels, sr, sr * 2 * channels, 2 * channels, 16)
    return hdr + b"data" + struct.pack("<I", len(data)) + data


def run_bin(cmd, data):
    r = subprocess.run(cmd, input=data, capture_output=True)
    if r.returncode != 0:
        die(f"{' '.join(map(str, cmd))} exited {r.returncode}: {r.stderr.decode(errors='replace')[:400]}")
    return r.stdout


class ProbModel:
    """Stands in for the model in the official functions: replays fixed probabilities."""

    def __init__(self, p):
        self.p = p
        self.i = 0

    def reset_states(self, *a):
        self.i = 0

    def __call__(self, x, sr):
        import torch
        v = self.p[self.i]
        self.i += 1
        return torch.tensor(float(v))


def official_segments(u, x_f32, model):
    import torch
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return u.get_speech_timestamps(torch.from_numpy(x_f32.copy()), model, sampling_rate=16000)


def official_stream(u, x_f32, model):
    import torch
    it = u.VADIterator(model, sampling_rate=16000)
    xs = frames_of(x_f32)
    ev = []
    for f in range(len(xs) // 512):
        e = it(torch.from_numpy(xs[f * 512:(f + 1) * 512].copy()))
        if e:
            ev.append(e)
    return ev


STRICT_GATE = 1e-5
# en_div200 is en.wav at 1/200 volume (-46 dB). On audio this quiet the official engines are not
# reproducible to 1e-5 themselves: PyTorch's answer moves by about 9e-5 from one machine to another.
# This case gets a wider probability gate. Threshold flips and segments are still checked exactly.
QUIET_GATES = {"en_div200": 1e-4}


def cmd_check(args):
    ver = args.model
    u = utils_vad(ver)
    jit = load_jit(ver)
    ort_s = ort_session(model_path(ver))
    onnx_wrapper = u.OnnxWrapper(str(model_path(ver)), force_onnx_cpu=True) if args.cli else None
    cases = corpus()
    print(f"silero.blood parity check against official Silero VAD {ver}: ONNX Runtime and PyTorch, 1 thread")
    print(f"{'case':16s} {'frames':>6s} {'vs ORT':>9s} {'vs JIT':>9s} {'ORT-JIT':>9s} {'>1e-5':>5s} {'flips':>5s} {'ties':>4s} {'margin':>8s}"
          + ("  segments  stream" if args.cli else ""))
    worst = 0.0
    worst_strict = 0.0
    failures = []
    notes = []
    en_hash = None
    for name, v in cases.items():
        x = v.astype(np.float32) / 32768
        ours = np.frombuffer(run_bin([args.bin], v.tobytes()), "<f4")
        o = run_ort(ort_s, x)
        j = run_jit(jit, x)
        if len(ours) != len(o):
            failures.append(f"{name}: {len(ours)} frames, want {len(o)}")
            print(f"{name:16s} frame count {len(ours)} != {len(o)}")
            continue
        if name == "en":
            en_hash = hashlib.sha256(ours.astype("<f4").tobytes()).hexdigest()
        a = ours.astype(np.float64)
        d_o = np.abs(a - o).max()
        d_j = np.abs(a - j).max()
        d_oj = np.abs(o.astype(np.float64) - j).max()
        # Every frame must be within the case's gate of ORT and of JIT, and on the same side of both
        # default thresholds as each of them.
        gate = QUIET_GATES.get(name, STRICT_GATE)
        off = np.maximum(np.abs(a - o), np.abs(a - j))
        n_bad = int((off > gate).sum())
        n_over = int((off > STRICT_GATE).sum())
        if name in QUIET_GATES:
            notes.append(f"{name} is very quiet audio and uses a {gate:.0e} gate: max {d_o:.2e} vs ORT, {d_j:.2e} vs "
                         f"JIT (ORT-JIT {d_oj:.2e}); {n_over} of {len(o)} frames are over {STRICT_GATE:.0e}")
        flips = int(sum(((a >= t) != (ref >= t)).sum() for t in (0.5, 0.35) for ref in (o, j)))
        margin = min(np.abs(o - t).min() for t in (0.5, 0.35))
        ties = int(sum((np.abs(o.astype(np.float64) - t) <= 1e-5).sum() for t in (0.5, 0.35)))
        worst = max(worst, d_o, d_j)
        row = f"{name:16s} {len(o):6d} {d_o:9.2e} {d_j:9.2e} {d_oj:9.2e} {n_over:5d} {flips:5d} {ties:4d} {margin:8.1e}"
        if n_bad:
            failures.append(f"{name}: {n_bad} frames off by more than {gate:.0e} (max {max(d_o, d_j):.2e})")
        if name not in QUIET_GATES:
            worst_strict = max(worst_strict, d_o, d_j)
        if flips:
            failures.append(f"{name}: {flips} threshold flips against the official engines")
        if ties:
            failures.append(f"{name}: {ties} tie frames within 1e-5 of a threshold need a human review")
        if args.cli:
            got = json.loads(run_bin([args.cli], wav_bytes(v)))
            seg_ok = True
            for label, model in (("JIT", jit), ("ORT", onnx_wrapper)):
                want = official_segments(u, x, model)
                if got != want:
                    seg_ok = False
                    failures.append(f"{name}: CLI segments differ from official get_speech_timestamps ({label})")
            # The same algorithm fed our own probabilities must agree exactly, ties or not.
            if got != official_segments(u, x, ProbModel(ours)):
                seg_ok = False
                failures.append(f"{name}: CLI segments differ from the official function on our probabilities")
            row += f"  {'same' if seg_ok else 'DIFF':>8s}"
            if name in ("en", "ru", "de", "es"):
                lines = run_bin([args.cli, "--stream"], wav_bytes(v)).decode().splitlines()
                ev = [json.loads(s) for s in lines]
                st_ok = ev == official_stream(u, x, jit) and ev == official_stream(u, x, ProbModel(ours))
                if not st_ok:
                    failures.append(f"{name}: --stream events differ from VADIterator")
                row += f"  {('same' if st_ok else 'DIFF') + ' (' + str(len(ev)) + ')':>6s}"
            else:
                row += f"  {'-':>6s}"
        print(row)
    print(f"worst difference on the {len(cases) - len(QUIET_GATES)} standard cases: {worst_strict:.2e} (gate {STRICT_GATE:.0e})")
    print(f"worst difference overall: {worst:.2e}")
    for note in notes:
        print("NOTE:", note)
    if en_hash:
        print(f"en.wav probabilities sha256: {en_hash}")
    if failures:
        for f in failures:
            print("FAIL:", f)
        sys.exit(1)
    print("PASS")


# ---------------------------------------------------------------- fuzz

def fuzz_cases(n, seed):
    rng = np.random.default_rng(seed)
    cases = []
    for i in range(n):
        frames = int(rng.choice([0, 1, 2, 5, 20, 100, 400, 1500, 3000], p=[.01, .02, .02, .1, .15, .2, .2, .2, .1]))
        if frames > 2:
            frames = int(rng.integers(frames // 2, frames + 1))
        # Speech-like runs: a two-state chain with random switch rates, plus noise near the thresholds.
        thr = float(rng.choice([0.5, rng.uniform(0.05, 0.95)]))
        neg = None if rng.random() < 0.6 else float(rng.uniform(0.0, thr))
        p = np.empty(frames, np.float32)
        state = rng.random() < 0.5
        stay = rng.uniform(0.6, 0.99)
        for f in range(frames):
            if rng.random() > stay:
                state = not state
            r = rng.random()
            if r < 0.1:
                p[f] = thr + rng.choice([-1, 1]) * rng.uniform(0, 0.01)
            elif r < 0.15:
                nt = max(thr - 0.15, 0.01) if neg is None else neg
                p[f] = nt + rng.choice([-1, 1]) * rng.uniform(0, 0.01)
            else:
                p[f] = rng.uniform(thr, 1.0) if state else rng.uniform(0.0, thr)
        p = np.clip(p, 0, 1).astype(np.float32)
        samples = frames * 512 - (int(rng.integers(0, 512)) if frames else 0)
        max_s = float("inf") if rng.random() < 0.5 else float(rng.choice([rng.uniform(0.05, 2.0), rng.uniform(2.0, 30.0)]))
        cases.append(dict(
            probs=p, samples=samples, threshold=thr, neg_threshold=neg,
            min_speech_ms=int(rng.choice([250, rng.integers(0, 1000)])),
            max_speech_s=max_s,
            min_silence_ms=int(rng.choice([100, rng.integers(0, 1000)])),
            speech_pad_ms=int(rng.choice([30, rng.integers(0, 200)])),
            min_silence_at_max_ms=int(rng.choice([98, rng.integers(0, 400)])),
            use_max_poss=bool(rng.random() < 0.6),
        ))
    return cases


def encode_fuzz(cases):
    out = io.BytesIO()
    out.write(struct.pack("<I", len(cases)))
    for c in cases:
        out.write(struct.pack(
            "<IQddIdIIIB", len(c["probs"]), c["samples"], c["threshold"],
            float("nan") if c["neg_threshold"] is None else c["neg_threshold"],
            c["min_speech_ms"], c["max_speech_s"], c["min_silence_ms"], c["speech_pad_ms"],
            c["min_silence_at_max_ms"], int(c["use_max_poss"])))
        out.write(c["probs"].astype("<f4").tobytes())
    return out.getvalue()


def cmd_fuzz(args):
    u = utils_vad(args.model)
    cases = fuzz_cases(args.n, args.seed)
    got = run_bin([args.bin], encode_fuzz(cases)).decode().splitlines()
    if len(got) != len(cases):
        die(f"{args.bin} printed {len(got)} lines for {len(cases)} cases")
    bad = 0
    segs = 0
    for i, (c, line) in enumerate(zip(cases, got)):
        want = u.get_speech_timestamps_from_probs(
            [float(v) for v in c["probs"]], sampling_rate=16000, threshold=c["threshold"],
            min_speech_duration_ms=c["min_speech_ms"], max_speech_duration_s=c["max_speech_s"],
            min_silence_duration_ms=c["min_silence_ms"], speech_pad_ms=c["speech_pad_ms"],
            neg_threshold=c["neg_threshold"], min_silence_at_max_speech=c["min_silence_at_max_ms"],
            use_max_poss_sil_at_max_speech=c["use_max_poss"], audio_length_samples=c["samples"])
        flat = [v for s in want for v in (s["start"], s["end"])]
        mine = [int(t) for t in line.split()]
        segs += len(want)
        if mine != flat:
            bad += 1
            if bad <= 5:
                print(f"case {i}: frames {len(c['probs'])} opts "
                      f"{ {k: v for k, v in c.items() if k != 'probs'} }\n  want {flat[:12]}\n  got  {mine[:12]}")
    print(f"ts_fuzz {args.model}: {len(cases) - bad}/{len(cases)} sequences identical ({segs} official segments)")
    if bad:
        sys.exit(1)
    print("PASS")


def wav_custom(data, sr=16000, channels=1, bits=16, code=1, extensible=False, data_size=None, extra=b""):
    if extensible:
        fmt = struct.pack("<HHIIHHHHIH14s", 0xFFFE, channels, sr, sr * channels * bits // 8, channels * bits // 8,
                          bits, 22, bits, 0, 1, b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71")
    else:
        fmt = struct.pack("<HHIIHH", code, channels, sr, sr * channels * bits // 8, channels * bits // 8, bits)
    size = len(data) if data_size is None else data_size
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + extra + b"data" + struct.pack("<I", size) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def cmd_inputs(args):
    """Input rules of the CLI: bad inputs exit 2 with a useful message; odd good inputs match the official code."""
    import torch
    import warnings
    u = utils_vad(args.model)
    jit = load_jit(args.model)
    en = read_wav_i16(audio_path("en"))
    pcm = en.astype("<i2").tobytes()
    fails = []

    def run(argv, data):
        return subprocess.run([args.cli] + argv, input=data, capture_output=True)

    bad = {
        "empty input": ([], b"", "no input"),
        "cut-off header": ([], wav_bytes(en)[:30], "cut off"),
        "MP3": ([], b"ID3\x04\x00\x00\x00\x00\x00\x00" + bytes(4000), "not a WAV"),
        "44.1 kHz": ([], wav_custom(pcm[:88200], sr=44100), "44100 Hz"),
        "24-bit": ([], wav_custom(bytes(9000), bits=24), "24-bit"),
        "8 kHz": ([], wav_custom(pcm[:16000], sr=8000), "8000 Hz"),
        "float WAV": ([], wav_custom(bytes(8000), bits=32, code=3), "PCM"),
        "path argument": (["audio.wav"], b"", "use: silero < audio.wav"),
        "unknown flag": (["--frobnicate"], b"", "unknown option"),
        "bad threshold": (["--threshold", "2"], b"", "--threshold"),
        "empty --raw": (["--raw"], b"", "no input"),
    }
    for label, (argv, data, want) in bad.items():
        r = run(argv, data)
        msg = r.stderr.decode(errors="replace").strip()
        ok = r.returncode == 2 and want in msg and r.stdout == b""
        print(f"{'ok' if ok else 'FAIL':4s} {label:16s} exit {r.returncode}: {msg[:110]}")
        if not ok:
            fails.append(label)

    x = en.astype(np.float32) / 32768
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want16 = u.get_speech_timestamps(torch.from_numpy(x.copy()), jit, sampling_rate=16000)
        x48 = np.repeat(x, 3)
        want48 = u.get_speech_timestamps(torch.from_numpy(x48.copy()), jit, sampling_rate=48000)
    en48 = np.repeat(en, 3).astype("<i2").tobytes()
    stereo = np.stack([en, en], 1).astype("<i2").tobytes()
    good = {
        "16 kHz mono": ([], wav_bytes(en), want16),
        "--raw": (["--raw"], pcm, want16),
        "extensible header": ([], wav_custom(pcm, extensible=True), want16),
        "ffmpeg size 0xFFFFFFFF": ([], wav_custom(pcm, data_size=0xFFFFFFFF), want16),
        "ffmpeg size 0": ([], wav_custom(pcm, data_size=0), want16),
        "odd LIST chunk": ([], wav_custom(pcm, extra=b"LIST" + struct.pack("<I", 3) + b"abc\x00"), want16),
        "stereo (same both)": ([], wav_custom(stereo, channels=2), want16),
        "48 kHz": ([], wav_custom(en48, sr=48000), want48),
        "data then trailer": ([], wav_custom(pcm, extra=b"") + b"LIST" + struct.pack("<I", 4) + b"junk", want16),
    }
    for label, (argv, data, want) in good.items():
        r = run(argv, data)
        got = json.loads(r.stdout) if r.returncode == 0 else None
        ok = got == want
        print(f"{'ok' if ok else 'FAIL':4s} {label:22s} exit {r.returncode}, {len(got or [])} segments")
        if not ok:
            fails.append(label)

    # --speech-only keeps exactly the samples of the official collect_chunks.
    r = run(["--speech-only"], wav_bytes(en))
    want = np.concatenate([en[s["start"]:s["end"]] for s in want16]).astype("<i2").tobytes()
    ok = r.returncode == 0 and r.stdout[:4] == b"RIFF" and r.stdout[44:] == want and len(r.stdout) == 44 + len(want)
    print(f"{'ok' if ok else 'FAIL':4s} --speech-only          {len(want) // 2} samples kept, same as collect_chunks")
    if not ok:
        fails.append("--speech-only")
    # --stream writes each event as it happens: the first event arrives before the input ends.
    p = subprocess.Popen([args.cli, "--raw", "--stream"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p.stdin.write(pcm[: 16000 * 2 * 3])
    p.stdin.flush()
    first = p.stdout.readline()
    p.stdin.close()
    p.wait()
    ok = first.startswith(b'{"start": ')
    print(f"{'ok' if ok else 'FAIL':4s} --stream               first event {first.strip().decode()} before end of input")
    if not ok:
        fails.append("--stream live")
    if fails:
        die(f"input checks failed: {', '.join(fails)}")
    print("PASS")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    p = sub.add_parser("pack")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(WHEELS))
    p.add_argument("--out", help="write here instead of silero/src/weights.blood")
    p = sub.add_parser("golden")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(WHEELS))
    p = sub.add_parser("check")
    p.add_argument("--bin", required=True)
    p.add_argument("--cli")
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(WHEELS))
    p = sub.add_parser("inputs")
    p.add_argument("--cli", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(WHEELS))
    p = sub.add_parser("fuzz")
    p.add_argument("--bin", required=True)
    p.add_argument("--n", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(WHEELS))
    args = ap.parse_args()
    {"fetch": cmd_fetch, "pack": cmd_pack, "golden": cmd_golden, "check": cmd_check, "fuzz": cmd_fuzz, "inputs": cmd_inputs}[args.cmd](args)


if __name__ == "__main__":
    main()
