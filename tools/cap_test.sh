#!/bin/sh
# The compiler must refuse every way to reach files, sockets or C functions from the CLI and the
# library. The manifests grant the CLI only .Env and .Stdio and the library nothing, so each probe
# below must fail `blood check` with a capability error. Each probe edits a temporary copy of the
# workspace; the real tree is never touched.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/silero-caps.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

MAIN='^pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env } fails { std.sys.IoError } {'
STEP='^pub fn Vad.step(mut v: Vad, pcm: \[f32; 512\]) -> f32 {'
CFILE='
extern service CFile {
    fn open(path: [u8], flags: i32) -> i32 = "open"
}'

# probe LABEL FILE SED_EXPR APPEND WANT
probe() {
    label=$1 file=$2 expr=$3 append=$4 want=$5
    rm -rf "$tmp/ws"
    mkdir "$tmp/ws"
    (cd "$root" && tar cf - --exclude ./vendor --exclude ./build --exclude ./.blood --exclude ./.git .) | (cd "$tmp/ws" && tar xf -)
    f="$tmp/ws/$file"
    cp "$f" "$f.orig"
    sed "$expr" "$f.orig" > "$f"
    if cmp -s "$f" "$f.orig"; then
        echo "FAIL $label: the probe edit did not apply"
        exit 1
    fi
    [ -z "$append" ] || printf '%s\n' "$append" >> "$f"
    rm "$f.orig"
    if out=$(cd "$tmp/ws" && blood check 2>&1); then
        echo "FAIL $label: blood check accepted it"
        exit 1
    fi
    if ! printf '%s' "$out" | grep -q "$want"; then
        echo "FAIL $label: refused for another reason:"
        printf '%s\n' "$out" | cut -c1-240 | head -5
        exit 1
    fi
    echo "ok   $label: $(printf '%s' "$out" | grep -o "rejected service_wiring: [^(]*" | head -1 | cut -c1-150)"
}

probe "CLI main reads a file" cli/src/main.blood \
    "s|$MAIN|pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env, std.sys.Fs } fails { std.sys.IoError, std.Malformed } {\\
    let leak = std.sys.Fs.read_text(\"/etc/passwd\")?|" "" \
    'package does not declare capability `.Fs`'
probe "CLI main asks for the network" cli/src/main.blood \
    "s|$MAIN|pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env, std.sys.Net } fails { std.sys.IoError } {|" "" \
    'package does not declare capability `.Net`'
probe "CLI main calls C open()" cli/src/main.blood \
    "s|$MAIN|pub fn main() -> u8 needs { std.sys.Stdio, std.sys.Env, CFile } fails { std.sys.IoError } {\\
    let fd = CFile.open(std.bytes.of_str(\"/etc/passwd\"), 0)|" "$CFILE" \
    'package does not declare capability `.Ffi`'
probe "Vad.step reads a file in its body" silero/src/vad.blood \
    "s|$STEP|&\\
    let leak = std.sys.Fs.read_text(\"/etc/passwd\") ?? \"\"|" "" \
    'needs `std.sys.Fs`, which the enclosing definition does not hold'
probe "Vad.step declares file access" silero/src/vad.blood \
    "s|$STEP|pub fn Vad.step(mut v: Vad, pcm: [f32; 512]) -> f32 needs { std.sys.Fs } {\\
    let leak = std.sys.Fs.read_text(\"/etc/passwd\") ?? \"\"|" "" \
    'needs `std.sys.Fs`, which the enclosing definition does not hold'
probe "Vad.step calls C open()" silero/src/vad.blood \
    "s|$STEP|&\\
    let fd = CFile.open(std.bytes.of_str(\"/etc/passwd\"), 0)|" "$CFILE" \
    'needs `silero.CFile`, which the enclosing definition does not hold'
echo PASS
