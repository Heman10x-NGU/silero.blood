<div align="center">

# silero.blood

**Silero VAD v6.3 voice activity detection rebuilt from scratch in 1,173 lines of pure [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22)**

**1.2 MB** single binary (live FP32 weights baked inside) · **16 min of audio in 64 ms** on Apple M4 (**15,000× real-time**) · **27 ms** cold start · **5.9 MB** peak RAM · Zero C, zero Python, zero `.Fs`/`.Net`/`.Ffi`

<p>
  <a href="https://github.com/Heman10x-NGU/silero.blood/stargazers"><img src="https://img.shields.io/github/stars/Heman10x-NGU/silero.blood?style=flat-square&color=E81728" alt="GitHub stars"></a>
  <img src="https://img.shields.io/badge/Blood-0.0.22-E81728?style=flat-square" alt="Blood 0.0.22">
  <img src="https://img.shields.io/badge/binary-1.2_MB_(with_weights)-E81728?style=flat-square" alt="1.2 MB binary with weights">
  <img src="https://img.shields.io/badge/speed-15%2C000x_realtime_(M4)-E81728?style=flat-square" alt="15,000x real-time on M4">
  <img src="https://img.shields.io/badge/RAM-5.9_MB_peak-111111?style=flat-square" alt="5.9 MB peak RAM">
  <img src="https://img.shields.io/badge/caps-zero_.Fs_.Net_.Ffi-111111?style=flat-square" alt="Zero Fs Net Ffi capabilities">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT License"></a>
</p>

<p>
  <a href="#quick-start"><b>Quick Start</b></a> ·
  <a href="#benchmarks"><b>Benchmarks</b></a> ·
  <a href="#how-28-of-the-onnx-floats-disappeared"><b>Dead Weights &amp; FFT</b></a> ·
  <a href="#accuracy--cross-platform-parity"><b>Parity</b></a> ·
  <a href="#compiler-enforced-capabilities"><b>Capabilities</b></a> ·
  <a href="#blood-voice-stack"><b>Blood Voice Stack</b></a>
</p>

<p>
  <b>Leave a star if you like bare-metal audio inference ⭐</b><br>
  PRs welcome for <b>Linux x86-64 / ARM64 speed benchmarks</b>, <b>8 kHz telephony support</b>, and <b>multi-stream batched LSTM kernels</b>.
</p>

<p>
  <img src="assets/launch_preview.gif" alt="silero.blood launch video preview" width="720">
</p>

</div>

---

`silero.blood` runs the full Silero VAD v6.3 16 kHz network in **1,173 lines of pure Blood** (zero C, zero FFI, zero Python, zero ONNX Runtime, zero PyTorch). It reads 16-bit PCM WAV or raw audio from standard input and writes speech timestamps, probabilities, streaming events, or speech-only WAV audio to standard output.

## Quick start

```console
$ blood build cli.main -o silero
$ silero --seconds < en.wav
[{"start": 0.000, "end": 1.982}, {"start": 2.690, "end": 4.638}, {"start": 4.962, "end": 6.846}, ...]
```

### Everyday CLI usage

```console
$ silero < audio.wav                         # speech segments in samples, as JSON
$ silero --seconds < audio.wav               # speech segments in seconds (3 decimals)
$ silero --probs < audio.wav                 # one speech probability per 512-sample frame
$ silero --speech-only < in.wav > out.wav    # 16 kHz mono WAV with non-speech stripped
$ silero --raw < audio.pcm                   # headerless 16 kHz mono 16-bit little-endian PCM
$ ffmpeg -i x.mp3 -f s16le -ar 16000 -ac 1 - | silero --raw --stream
{"start": 0}
{"end": 31712}
...
```

Input is a 16-bit PCM WAV at 16 kHz or an exact multiple (32 kHz, 48 kHz), where every Nth sample is kept as the official code does; stereo is averaged to mono. Unsupported formats exit with code `2` and print the exact `ffmpeg` command to convert them:

```console
ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le -f wav - | silero
```

Flags match the defaults of the official `get_speech_timestamps`: `--threshold` (`0.5`), `--min-speech-ms` (`250`), `--min-silence-ms` (`100`), `--speech-pad-ms` (`30`), and `--max-speech-s` (no limit). Run `silero --help` for the full list.

### Using `silero` as a Blood library

Each stream holds **`1,280 bytes`** of state (`ctx[64]`, `h[128]`, `c[128]`) with **zero heap allocations per frame**, enforced in tests by `@budget(max_heap_allocs: 0)`. The `silero` package declares `caps: []` and shares the read-only weight constants across any number of streams.

```blood
let vad = silero.Vad.new()
let prob = vad.step_i16(frame_1024_bytes) // 512 PCM16 samples (32 ms at 16 kHz)
```

---

## Benchmarks

All numbers below come from `bench/run_bench.py` on an **Apple M4 (10 cores), macOS 27.2**, with every engine running the exact same Silero VAD v6.3 16 kHz model on the official 60 s English test file (`en.wav`, 1,875 frames). The table shows the first of two runs, which agree within 2.8% on every compared metric. Raw tables and per-phase load averages live in [`bench/results/`](bench/results/).

| Measured on Apple M4 (10 cores) | **silero.blood** | PyTorch 2.5.1 (`.jit`) | ONNX Runtime 1.32 (streaming) | ONNX Runtime 1.32 (sequence model) |
|---|---:|---:|---:|---:|
| **60 s warm, best (1 thread)** | **20.5 ms** (`2,927×` RT) | 131.3 ms (`6.4×` slower) | 117.2 ms (`5.7×` slower) | 86.1 ms (`4.2×` slower) |
| **Whole cold process, best (60 s)** | **27 ms** | 670 ms (`24.8×` slower) | 184 ms (`6.8×` slower) | 151 ms (`5.6×` slower) |
| **16 streams × 60 s (10 threads)** | **64 ms** (`15,000×` RT) | 844 ms (`13.2×` slower) | 651 ms (`10.2×` slower) | 272 ms (`4.3×` slower) |
| **16 streams × 60 s (1 thread)** | **326 ms** | 2,141 ms (`6.6×` slower) | 1,374 ms (`4.2×` slower) | 1,382 ms (`4.2×` slower) |
| **Mean / p99 per 32 ms frame** | **10.9 / 13.5 µs** | 71.1 / 81.2 µs | 62.8 / 70.7 µs | 46.0 µs / n/a |
| **Peak memory (max RSS)** | **5.9 MB** | 216.9 MB (`36.8×`) | 75.4 MB (`12.8×`) | 89.5 MB (`15.2×`) |
| **Runtime + model on disk** | **1.2 MB** | 286.4 MB (`238×`) | 85.5 MB (`71×`) | 84.5 MB (`70×`) |

**Honest benchmark caveats:**
- **Apple M4 only:** Speed is measured only on one Apple M4. Linux and Windows CI verify correctness and bit-identical probabilities, skipping the speed check, so this README makes no Linux or x86 speed claims.
- **Rival per-frame overhead:** PyTorch and streaming ONNX Runtime per-frame times include Python call overhead. ONNX Runtime's official sequence model runs 512 frames per call to minimize that overhead; `silero.blood` stays `4.2×` faster on 1 stream and `4.3×` (`4.2×` to `4.9×` across the two runs) on 16 streams.
- **Disk footprint:** Counts the installed `torch` or `onnxruntime` package folder plus the model file (Python itself and NumPy are not counted).
- **16 kHz CPU only:** No 8 kHz telephony model and no GPU backend in v0.1.0.

---

## How 28% of the ONNX floats disappeared

The official Silero VAD v6.3 16 kHz ONNX graph stores **309,633 floats**, yet only **223,105** are live learned weights:

| Component in official v6.3 ONNX | Floats | Share | What `silero.blood` does |
|---|---:|---:|---|
| Fixed STFT basis (`forward_basis_buffer`, `258 × 256`) | 66,048 | 21.3% | Replaced with a 4-lane SIMD Stockham radix-4 FFT (`stft.blood`), matching the stored table to `7.7e-8` |
| Dead conv taps (`encoder.2` tap 0, `encoder.3` taps 0 & 2) | 20,480 | 6.6% | Dropped. Their filter edges only ever multiply zero padding. |
| **Live FP32 weights** | **223,105** | **72.1%** | **Stored untouched, bit for bit (`892,420` bytes), repacked into SIMD panels inside the `1.2 MB` binary** |
| **Total** | **309,633** | **100%** | |

`tools/gate0.py pack` proves the dead-weight claim automatically on every verification run: it overwrites all `20,480` dead taps in the official ONNX graph with random Gaussian noise (`N(0, 100)`) and asserts that official ONNX Runtime's output on `en.wav` stays **bit-identical**.

Combined with skipping zero-padding taps in `conv1` and `conv2`, multiply-adds per 32 ms frame drop from **679,552** to **353,664** (plus ~25,400 FFT ops), executed with explicit `std.simd.f32x8` / `f32x4` kernels and branchless SIMD `exp8` / `sigm8` / `tanh8`.

---

## Accuracy & cross-platform parity

- **Exact live weights:** All `223,105` live FP32 weights of Silero VAD v6.3 are baked in unmodified, bit for bit (no quantization, no retraining).
- **14 of 15 test cases:** Every frame's speech probability is within **`5.1e-6`** of both ONNX Runtime and PyTorch on macOS arm64, Linux x86-64, Linux arm64, and Windows x86-64.
- **Case 15 (`en_div200`, audio turned down 200× / -46 dB):** Within **`9.4e-5`** of both official engines across all four platforms, with **zero threshold flips**. PyTorch's own output on this file shifts by about `9e-5` between machines/BLAS backends, so `tools/gate0.py check` enforces `1e-4` on `en_div200` and `1e-5` on the other 14 cases while hard-failing on any threshold flip.
- **Exact timestamps:** Speech segments match official `get_speech_timestamps` identically on all **15 of 15** test cases across all four platforms, and on **10,000 of 10,000** random fuzz sequences (`174,405` segments). `--stream` events match `VADIterator` on all four language files (`en`, `ru`, `de`, `es`).
- **Bit-identical across OS and CPU architectures:** The 1,875 probabilities on `en.wav` hash to the exact same SHA-256 on macOS arm64, Linux x86-64, Linux arm64, and Windows x86-64 (verified by the `same-bits` CI job):
  `01f71f07d0c58a81753988945e46680b1e5b8ac32864db43854ca355fb7c9221`

---

## Compiler-enforced capabilities

Voice audio comes from untrusted microphones and callers, so the package manifests lock down permissions at compile time:

```text
cli    (cli/package.blood)     caps: [.Env, .Stdio]
  └── silero (silero/package.blood)  caps: []
```

- `silero audio.wav` is an error on purpose. Your shell opens the file and hands bytes over stdin (`silero < audio.wav`).
- `tools/cap_test.sh` tries **six break-in edits** (reading `/etc/passwd`, requesting `.Net`, or calling C `open()` via FFI from either `cli` or `silero`), and the Blood compiler refuses all six.
- On **macOS**, the release binary links only `libSystem` and imports no `open`, `socket`, or `connect` (it imports `dlsym` for the Blood runtime's three fixed lookups: `backtrace`, `dladdr`, and `proc_pid_rusage`).
- On **Linux**, the release binary links only `libc` and imports no socket functions (Blood 0.0.22's Linux runtime imports `open` from `libc`, while package code still cannot declare `.Fs`, `.Net`, or `.Ffi`). There are zero third-party dependencies.

---

## Blood Voice Stack

`silero.blood` is built to pair directly with the rest of the zero-Python Blood inference stack:

- **[`silero.blood`](https://github.com/Heman10x-NGU/silero.blood)** (VAD): `1.2 MB` binary, `15,000×` real-time on M4, `caps: []`
- **[`whisper.blood`](https://github.com/Heman10x-NGU/whisper.blood)** (STT): `453 KB` binary, `432×` real-time on Apple Metal, zero `.Net`
- **[`llama.blood`](https://github.com/Heman10x-NGU/llama.blood)** (LLM): Metal + CUDA inference engine with up to 64 shared-prefix agents

---

## Build & verify

You need [Blood `0.0.22`](https://github.com/anomalyco/blood/releases/tag/v0.0.22).

```console
$ blood build cli.main -o silero
$ tools/verify.sh        # end-to-end check: pack, tests, parity, fuzz, caps, size, imports
```

`tools/verify.sh` downloads the official Silero v6.3 wheel and test audio (SHA-256 verified), repacks `weights.blood` and compares it byte for byte against the committed file, runs `blood check`, `blood lint`, unit tests (including `@budget(max_heap_allocs: 0)`), 15-case parity against PyTorch and ONNX Runtime, 10,000 fuzz sequences, 22 input-handling checks, 6 capability break-in probes, binary size check (`<= 1.3 MB`), and symbol import checks.

The default model is v6.3. `tools/gate0.py pack --model v5.1.2` packs the older v5.1.2 weights, and the same code passes the strict parity check on them.

**Things to know:**
- `--stream` follows official `VADIterator`: it reports a start immediately and has no minimum speech length, so its segments can differ from file mode on the same audio.
- A frame whose probability lands within `1e-5` of a threshold can flip between engines. `tools/gate0.py check` counts these ties; none of the 15 test cases has one.

## License

MIT, see [LICENSE](LICENSE). The model weights are from [Silero VAD](https://github.com/snakers4/silero-vad), also MIT; see [THIRD_PARTY.md](THIRD_PARTY.md). This project is not affiliated with the Silero team.
