#!/bin/sh
# Installs `telvaxup`, the Telvax version manager, from a release archive or from source.
# Usage: curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install-telvaxup.sh | sh
#        TELVAXUP_HOME=dir          install into dir/bin and dir/shims (default: ~/.telvaxup)
#        TELVAXUP_NO_MODIFY_PATH=1  do not add dir/shims to PATH
#        TELVAX_DOWNLOAD_BASE=url   a mirror of https://github.com/telvax/telvax/releases
set -eu

repo="telvax/telvax"
prefix="${TELVAXUP_HOME:-$HOME/.telvaxup}"
releases="${TELVAX_DOWNLOAD_BASE:-https://github.com/$repo/releases}"

fail() { echo "error: $*" >&2; exit 1; }
sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then shasum -a 256 "$1" | cut -d ' ' -f 1
  else fail "need sha256sum or shasum to check the download"
  fi
}
add_to_path() {
  dir="$1"
  mark="# added by the telvax installer"
  line="export PATH=\"$dir:\$PATH\""
  case "${SHELL:-}" in
    */zsh) rc="${ZDOTDIR:-$HOME}/.zshrc" ;;
    */bash)
      if [ "$(uname -s)" = Darwin ]; then rc="$HOME/.bash_profile"; else rc="$HOME/.bashrc"; fi
      ;;
    */fish)
      rc="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/telvax.fish"
      line="set -gx PATH \"$dir\" \$PATH"
      ;;
    *) rc="$HOME/.profile" ;;
  esac
  if [ -f "$rc" ] && grep -qF "$line" "$rc"; then
    echo "$rc already adds $dir to PATH: open a new terminal"
  elif mkdir -p "$(dirname "$rc")" && printf '\n%s %s\n' "$line" "$mark" >>"$rc"; then
    echo "added $dir to PATH in $rc"
    echo "open a new terminal, or run now:  $line"
  else
    echo "could not write $rc; add this line to your shell's startup file:  $line"
  fi
}

main() {
  ext=tar.gz
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target="aarch64-apple-darwin" ;;
    Darwin-x86_64) target="x86_64-apple-darwin" ;;
    Linux-aarch64 | Linux-arm64) target="aarch64-unknown-linux-gnu" ;;
    Linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
    MINGW64_NT-*-x86_64 | MSYS_NT-*-x86_64 | CYGWIN_NT-*-x86_64)
      target="x86_64-pc-windows-gnu"; ext=zip ;;
    *) target="" ;;
  esac

  if [ -n "$target" ] && command -v curl >/dev/null 2>&1; then
    url="$releases/latest/download/telvaxup-$target.$ext"
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    status=0
    curl -fsSL "$url" -o "$tmp/telvaxup.$ext" || status=$?
    if [ "$status" = 0 ]; then
      curl -fsSL "$url.sha256" -o "$tmp/sha256" || fail "could not download the checksum, $url.sha256"
      want="$(cut -d ' ' -f 1 "$tmp/sha256")"
      got="$(sha256_of "$tmp/telvaxup.$ext")"
      [ "$want" = "$got" ] || fail "the checksum does not match; nothing was installed"
      mkdir "$tmp/bin"
      if [ "$ext" = zip ]; then
        command -v unzip >/dev/null 2>&1 || fail "unzip is needed to extract the Windows build"
        unzip -q "$tmp/telvaxup.zip" -d "$tmp/bin"
      else
        tar -xzf "$tmp/telvaxup.tar.gz" -C "$tmp/bin"
      fi
      suffix=
      case "$target" in *-windows-*) suffix=.exe ;; esac
      "$tmp/bin/telvaxup$suffix" --version >/dev/null ||
        fail "the downloaded program does not run on this system; nothing was installed"
      mkdir -p "$prefix/bin"
      mv -f "$tmp/bin/telvaxup$suffix" "$prefix/bin/"
      echo "installed telvaxup to $prefix/bin"
    elif [ "$status" = 22 ] || [ "$status" = 37 ]; then
      echo "no telvaxup archive for $target at $url, building from source" >&2
    else
      fail "download failed (curl exit $status); try again"
    fi
  fi

  if [ ! -x "$prefix/bin/telvaxup" ] && [ ! -x "$prefix/bin/telvaxup.exe" ]; then
    command -v cargo >/dev/null 2>&1 || fail "install Rust first: https://rustup.rs"
    cargo install --locked --git "https://github.com/$repo" telvaxup --root "$prefix"
  fi
  "$prefix/bin/telvaxup" shims || true
  case ":$PATH:" in
    *":$prefix/shims:"*) ;;
    *)
      if [ -n "${TELVAXUP_NO_MODIFY_PATH:-}" ]; then
        echo "add it to PATH:  export PATH=\"$prefix/shims:\$PATH\""
      else
        add_to_path "$prefix/shims"
      fi
      ;;
  esac
  echo "check it with:  telvaxup --help"
}

main "$@"
