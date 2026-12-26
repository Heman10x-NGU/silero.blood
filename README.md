<div align="center">

# silero.blood

**Silero VAD v6.3 voice activity detection in one 1.2 MB binary.**

Written in Blood. No Python, no ONNX Runtime, no PyTorch.

`silero < audio.wav`

</div>

---

silero.blood runs the full Silero VAD v6.3 16 kHz network (a small neural net that tells you
when someone is speaking) and prints the speech segments. It reads audio from standard input
and writes JSON to standard output.

```console
$ silero --seconds < en.wav
[{"start": 0.000, "end": 1.982}, {"start": 2.690, "end": 4.638}, {"start": 4.962, "end": 6.846}, ...]
```

## What is measured

All numbers below come from `bench/run_bench.py` on an Apple M4 (10 cores), macOS 27.2,
with every engine running the same Silero VAD v6.3 model on the same 60 s English file.
The table shows the first of two runs, which agree within 2.8% on every number compared.
The raw tables, with the machine load at the start of each phase, are in
[`bench/results/`](bench/results/).

| Measured on Apple M4 | silero.blood | PyTorch 2.5.1 | ONNX Runtime 1.32 | ONNX Runtime 1.32, official sequence model |
|---|---|---|---|---|
| 60 s of audio, warm, best | 20.5 ms | 131.3 ms | 117.2 ms | 86.1 ms |
| Whole cold process, best | 27 ms | 670 ms | 184 ms | 151 ms |
| Time per 32 ms frame, p99 | 13.5 µs | 81.2 µs | 70.7 µs | n/a |
| Peak memory | 5.9 MB | 216.9 MB | 75.4 MB | 89.5 MB |
| Runtime plus model on disk | 1.2 MB | 286.4 MB | 85.5 MB | 84.5 MB |

On this machine silero.blood is about 6x faster than PyTorch and ONNX Runtime and about 4x
faster than the official sequence model. A whole silero.blood process, start to finish, takes
27 ms for 60 s of audio. The PyTorch process takes 670 ms for the same job.

The 20.5 ms run uses one thread, about 2,927x real time. With 10 threads on the 10 M4 cores,
silero.blood processes 16 streams of 60 s each in 63 to 64 ms across the two runs, about
15,000x real time.

Speed numbers exist only for Apple M4. On Linux the CI workflow runs the correctness checks
and skips the speed check, so this README gives no Linux or x86 speed numbers.

## How close it is to the official model

- The binary holds the 223,105 live FP32 weights of the v6.3 16 kHz network, bit for bit.[^1]
- On 14 of 15 test audio cases, every frame's speech probability is within 5.1e-6 of both
  ONNX Runtime and PyTorch on macOS arm64, Linux x86-64, Linux arm64, and Windows x86-64.
- The 15th case, `en_div200`, is the English file turned down 200 times (very quiet audio).
  There silero.blood is within 9.4e-5 of both official engines on those four platforms, and no
  frame crosses a speech threshold. PyTorch's own answer on this file moves by about 9e-5
  from one machine to another, so `tools/gate0.py check` allows 1e-4 on this case and 1e-5
  on the other 14.
- Speech segments match the official `get_speech_timestamps` exactly on all 15 cases on all
  four platforms, and on 10,000 random probability sequences. `--stream` events match the
  official `VADIterator` on the four language files.
- The probabilities for `en.wav` are bit-identical on all four platforms (SHA-256
  `01f71f07d0c58a81753988945e46680b1e5b8ac32864db43854ca355fb7c9221`).

[^1]: The ONNX file holds 309,633 floats. 66,048 of them are the STFT table (a fixed
  window-times-cosine table), which silero.blood computes with an FFT instead of storing.
  20,480 are dead conv taps that never touch the output. `tools/gate0.py pack` proves both:
  it rebuilds the STFT table to within 1e-7, and it fills the dead taps with random noise
  and checks that ONNX Runtime's output stays bit-identical.

## What it cannot do

The compiler proves it cannot open files or sockets. The package manifest grants the
command-line tool only standard input and output and its command-line arguments, and the
library that runs the model gets no permissions at all. `tools/cap_test.sh` tries six ways to
sneak file or network access in, and the compiler refuses every one.

On macOS the release binary links only the system C library and imports no `open`,
`socket`, or `connect`. It does import `dlsym`, which the Blood runtime uses to look up
three fixed names: `backtrace`, `dladdr`, and `proc_pid_rusage`. On Linux the release binary
links only `libc` and imports no socket functions (Blood 0.0.22's Linux runtime imports
`open` from `libc`, while package code still cannot use `.Fs`, `.Net`, or `.Ffi`). There are
no third-party dependencies.

## Use

```console
$ silero < audio.wav                         # segments in samples, as JSON
$ silero --seconds < audio.wav               # segments in seconds
$ silero --probs < audio.wav                 # one probability per 512-sample frame
$ silero --speech-only < in.wav > out.wav    # a WAV of the speech only
$ silero --raw < audio.pcm                   # headerless 16 kHz mono 16-bit PCM
$ ffmpeg -i x.mp3 -f s16le -ar 16000 -ac 1 - | silero --raw --stream
{"start": 0}
{"end": 31712}
...
```

Input is a 16-bit PCM WAV at 16 kHz or a multiple of it (32 kHz, 48 kHz), where every Nth
sample is kept as the official code does. Stereo is averaged. Anything else exits with
code 2 and prints the ffmpeg command that converts it:

```console
ffmpeg -i INPUT -ar 16000 -ac 1 -c:a pcm_s16le -f wav - | silero
```

Options use the defaults of the official `get_speech_timestamps`: `--threshold`,
`--min-speech-ms`, `--min-silence-ms`, `--speech-pad-ms`, and `--max-speech-s`.
Run `silero --help` for the full list.

Things to know:

- `silero file.wav` is an error on purpose. Audio comes from standard input.
- `--stream` follows the official `VADIterator`: it reports a start at once and has no
  minimum speech length, so its segments can differ from file mode on the same audio.
- A frame whose probability lands within 1e-5 of the threshold can flip between engines.
  `tools/gate0.py check` counts these ties. None of the test cases has one.

## Build

You need Blood 0.0.22.

```console
$ blood build cli.main -o silero
$ tools/verify.sh        # the checks below, end to end
```

`tools/verify.sh` downloads the official v6.3 wheel and test audio, checks their hashes,
repacks the weights and compares them with the committed file, then runs the tests,
parity, fuzzing, bad-input, capability, size, and import checks.

The default model is v6.3. `tools/gate0.py pack --model v5.1.2` packs the older v5.1.2
weights, and the same code passes the strict parity check on them.

The CI workflow runs these checks on macOS arm64, Linux x86-64, and Linux arm64, with Windows
x86-64 marked experimental. It skips the speed check.

## License

MIT, see [LICENSE](LICENSE). The model weights are from Silero VAD, also MIT; see
[THIRD_PARTY.md](THIRD_PARTY.md). This project is not affiliated with the Silero team.
