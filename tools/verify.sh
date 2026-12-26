#!/bin/sh
# One command to check everything. Exits nonzero on the first failure.
#
#   tools/verify.sh
#
# Environment:
#   SILERO_PY      Python 3.12 with tools/requirements.txt (default: vendor/py/bin/python, created
#                  with uv when missing)
#   SILERO_VENDOR  where downloads live (default: vendor/); reuse one to skip downloading again
#   SILERO_SPEED   1 forces the 24 ms speed gate even above load 3, 0 skips it (default: run it
#                  only when the 1-minute load average is 3 or less)
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
export PATH="$HOME/.blood/bin:$HOME/.local/blood:$PATH"

step() { printf '\n== %s\n' "$*"; }
fail() { printf 'FAIL: %s\n' "$*"; exit 1; }
os=$(uname -s)
case "$os" in MINGW*|MSYS*|CYGWIN*) os=Windows; exe=.exe ;; *) exe= ;; esac

step "toolchain"
blood --version
blood --version | grep -q "^blood 0.0.22 " || fail "workspace.blood pins blood 0.0.22"

step "python environment"
py=${SILERO_PY:-}
if [ -z "$py" ]; then
    py=vendor/py/bin/python
    [ "$os" = Windows ] && py=vendor/py/Scripts/python.exe
    if [ ! -x "$py" ]; then
        uv venv -q -p 3.12 vendor/py
        uv pip install -q -p "$py" -r tools/requirements.txt
    fi
fi
"$py" -c "import torch, onnxruntime, numpy; print('python', __import__('sys').version.split()[0], 'torch', torch.__version__, 'onnxruntime', onnxruntime.__version__)"
gate0() { "$py" tools/gate0.py "$@"; }

step "gate 0: fetch (hash checked), pack, and rebuild weights.blood byte for byte"
gate0 fetch
tmp=$(mktemp -d "${TMPDIR:-/tmp}/silero-verify.XXXXXX")
trap 'rm -rf "$tmp"' EXIT
gate0 pack --out "$tmp/weights.blood"
cmp -s "$tmp/weights.blood" silero/src/weights.blood || fail "silero/src/weights.blood differs from a fresh pack of the official model"
echo "ok   silero/src/weights.blood equals a fresh pack"
gate0 pack --model v5.1.2 --out "$tmp/weights_v5.blood" > /dev/null
echo "ok   pack --model v5.1.2 passes the same assertions"

step "blood check, lint, test"
blood check 2>&1 | cut -c1-240
lint=$(blood lint 2>&1 | cut -c1-240)
echo "$lint"
echo "$lint" | grep -q "^ok: 0 lint findings" || fail "blood lint has findings"
blood test 2>&1 | cut -c1-240 | tail -3
blood test 2>&1 | tail -1 | grep -q "failed=0" || fail "blood test"

step "release builds"
mkdir -p build
for e in cli.main:silero dev.probs.main:probs dev.warm.main:warm dev.streams.main:streams dev.ts_fuzz.main:ts_fuzz; do
    blood build "${e%%:*}" -o "build/${e##*:}$exe" 2>&1 | cut -c1-240 | tail -1
done

step "parity: 15 cases against ONNX Runtime and PyTorch; segments and --stream against the official code"
gate0 check --bin "build/probs$exe" --cli "build/silero$exe" 2>&1 | grep -v -i warning | tee "$tmp/check.txt"
grep -q "^PASS" "$tmp/check.txt" || fail "parity check"
grep "probabilities sha256" "$tmp/check.txt" | awk '{print $NF}' > build/en_probs.sha256

step "ts_fuzz: 10,000 random sequences against get_speech_timestamps_from_probs"
gate0 fuzz --bin "build/ts_fuzz$exe" 2>&1 | grep -v -i warning | tee "$tmp/fuzz.txt"
grep -q "^PASS" "$tmp/fuzz.txt" || fail "ts_fuzz"

step "input rules"
gate0 inputs --cli "build/silero$exe" 2>&1 | grep -v -i warning | tee "$tmp/inputs.txt"
grep -q "^PASS" "$tmp/inputs.txt" || fail "input rules"

step "capabilities: the compiler refuses files, sockets and C calls"
tools/cap_test.sh

step "size: the CLI is 1.3 MB or less"
size=$(wc -c < "build/silero$exe" | tr -d ' ')
echo "build/silero$exe: $size bytes"
[ "$size" -le 1300000 ] || fail "the CLI is $size bytes, over 1,300,000"

step "imports: no file or socket functions"
case "$os" in
    Darwin)
        otool -L build/silero
        imports=$(nm -u build/silero | sed 's/^_//')
        bad=$(printf '%s\n' "$imports" | grep -x -E 'open|open64|openat|openat64|open\$NOCANCEL|creat|fopen|fopen64|socket|connect|bind|listen|accept|sendto|recvfrom|getaddrinfo' || true)
        [ -z "$bad" ] || fail "the CLI imports: $bad"
        echo "ok   $(printf '%s\n' "$imports" | grep -c .) imported symbols, none of them opens a file or a socket" ;;
    Linux)
        ldd build/silero || true
        imports=$(nm -D --undefined-only build/silero | awk '{print $NF}' | sed 's/@.*//')
        # Blood 0.0.22's Linux runtime itself imports libc `open`; package code is checked by cap_test.sh.
        bad=$(printf '%s\n' "$imports" | grep -x -E 'open64|openat|openat64|creat|fopen|fopen64|socket|connect|bind|listen|accept|sendto|recvfrom|getaddrinfo' || true)
        [ -z "$bad" ] || fail "the CLI imports: $bad"
        echo "ok   $(printf '%s\n' "$imports" | grep -c .) imported symbols, no socket functions (Blood 0.0.22 Linux runtime imports open)" ;;
    *)
        echo "not checked on $os" ;;
esac

step "speed: warm 60 s of audio in 24 ms or less"
load=$("$py" -c "import os; print(round(os.getloadavg()[0], 2))" 2>/dev/null || echo 0)
speed=${SILERO_SPEED:-auto}
if [ "$speed" = 0 ] || { [ "$speed" = auto ] && ! "$py" -c "import sys; sys.exit(0 if $load <= 3 else 1)"; }; then
    echo "skipped: 1-minute load average $load (set SILERO_SPEED=1 to force)"
else
    best=$("build/warm$exe" < "${SILERO_VENDOR:-vendor}/audio/en.pcm" | "$py" -c "import json, sys; print(json.load(sys.stdin)['best_ns'] / 1e6)")
    echo "warm 60 s best: $best ms at load $load"
    if [ "$os" = Darwin ] && [ "$(uname -m)" = arm64 ]; then
        "$py" -c "import sys; sys.exit(0 if $best <= 24 else 1)" || fail "warm best $best ms is over 24 ms"
    else
        echo "(the 24 ms gate is defined for the Apple M4; reported only on this machine)"
    fi
fi

printf '\nALL CHECKS PASSED\n'
