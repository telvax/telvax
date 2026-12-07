#!/bin/sh
# Tests of scripts/install.sh against a fake release on disk: sh scripts/test-install.sh
set -eu
here="$(cd "$(dirname "$0")" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

case "$(uname -s)-$(uname -m)" in
  Darwin-arm64) target="aarch64-apple-darwin" ;;
  Darwin-x86_64) target="x86_64-apple-darwin" ;;
  Linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
  *) target="aarch64-unknown-linux-gnu" ;;
esac

# release <folder> <version> [exit status of the fake program]
release() {
  mkdir -p "$tmp/releases/$1" "$tmp/pack"
  printf '#!/bin/sh\necho "telvax %s"\nexit %s\n' "$2" "${3:-0}" >"$tmp/pack/telvax"
  printf '#!/bin/sh\n' >"$tmp/pack/tvpm"
  chmod +x "$tmp/pack/telvax" "$tmp/pack/tvpm"
  file="$tmp/releases/$1/telvax-$target.tar.gz"
  tar -czf "$file" -C "$tmp/pack" telvax tvpm
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$file"; else shasum -a 256 "$file"; fi >"$file.sha256"
}

install() {
  HOME="$tmp/home" SHELL="$shell" PATH="/usr/bin:/bin" TELVAX_HOME="" TELVAX_LITE="" ZDOTDIR="" XDG_CONFIG_HOME="" TELVAX_NO_MODIFY_PATH="" \
    TELVAX_DOWNLOAD_BASE="file://$tmp/releases" sh "$here/install.sh" "$@" >"$tmp/log" 2>&1
}

check() {
  "$@" || { echo "FAILED: $*" >&2; cat "$tmp/log" >&2; exit 1; }
}

release latest/download 1.2.0
release download/v1.1.0 1.1.0
bin="$tmp/home/.telvax/bin"
mkdir -p "$tmp/home"
shell=/bin/bash
[ "$(uname -s)" = Darwin ] && rc="$tmp/home/.bash_profile" || rc="$tmp/home/.bashrc"

check install
check test "$("$bin/telvax")" = "telvax 1.2.0"
check test "$(cat "$bin/.telvax-install")" = telvax
check grep -qF "export PATH=\"$bin:\$PATH\"" "$rc"
check install
check test "$(grep -c 'telvax installer' "$rc")" = 1

check install v1.1.0
check test "$("$bin/telvax")" = "telvax 1.1.0"

shell=/usr/bin/zsh
check install
check test -f "$tmp/home/.zshrc"
shell=/usr/bin/fish
check install
check grep -q '^set -gx PATH' "$tmp/home/.config/fish/conf.d/telvax.fish"

shell=/bin/bash
rm "$rc"
check env TELVAX_NO_MODIFY_PATH=1 HOME="$tmp/home" PATH=/usr/bin:/bin \
  TELVAX_DOWNLOAD_BASE="file://$tmp/releases" sh "$here/install.sh" 1.1.0 >"$tmp/log"
check test ! -e "$rc"

# A wrong checksum, or a program that does not run, leaves the old install as it was.
release latest/download 1.3.0
echo "0000  x" >"$tmp/releases/latest/download/telvax-$target.tar.gz.sha256"
check eval '! install'
check grep -q "checksum does not match" "$tmp/log"
check test "$("$bin/telvax")" = "telvax 1.1.0"
release latest/download 1.3.0 1
check eval '! install'
check grep -q "does not run on this system" "$tmp/log"
check test "$("$bin/telvax")" = "telvax 1.1.0"

echo "install.sh: ok"
