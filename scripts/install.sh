#!/bin/sh
# Installs `telvax` and `tvpm` from a release archive or, if there is none for this system, builds them
# from source.
# Usage: scripts/install.sh [version]     (default: the latest stable release)
#        TELVAX_LITE=1               a ~10 MB build without SQL and Parquet
#        TELVAX_HOME=dir             install into dir/bin (default: ~/.telvax)
#        TELVAX_NO_MODIFY_PATH=1     do not add the folder to PATH in your shell's startup file
#        TELVAX_DOWNLOAD_BASE=url    a mirror of https://github.com/telvax/telvax/releases
set -eu

repo="telvax/telvax"

fail() {
  echo "error: $*" >&2
  exit 1
}

sha256_of() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | cut -d ' ' -f 1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | cut -d ' ' -f 1
  else
    fail "need sha256sum or shasum to check the download"
  fi
}

# Adds $1 to PATH in the startup file of the user's shell, once.
add_to_path() {
  dir="$1"
  mark="# added by the telvax installer"
  line="export PATH=\"$dir:\$PATH\""
  case "${SHELL:-}" in
    */zsh) rc="${ZDOTDIR:-$HOME}/.zshrc" ;;
    */bash)
      # A terminal of macOS starts a login shell, which does not read .bashrc.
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

# The whole script is in a function, so a download cut in the middle runs nothing.
main() {
  version="${1:-latest}"
  version="${version#v}"
  prefix="${TELVAX_HOME:-$HOME/.telvax}"
  releases="${TELVAX_DOWNLOAD_BASE:-https://github.com/$repo/releases}"
  asset=telvax
  [ -n "${TELVAX_LITE:-}" ] && asset=telvax-lite

  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target="aarch64-apple-darwin" ;;
    Darwin-x86_64) target="x86_64-apple-darwin" ;;
    Linux-aarch64 | Linux-arm64) target="aarch64-unknown-linux-gnu" ;;
    Linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
    *) target="" ;;
  esac

  if [ -n "$target" ] && command -v curl >/dev/null 2>&1; then
    # `latest` is the newest stable release: GitHub leaves the pre-releases out of it.
    if [ "$version" = latest ]; then
      url="$releases/latest/download/$asset-$target.tar.gz"
    else
      url="$releases/download/v$version/$asset-$target.tar.gz"
    fi
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    echo "downloading $url"
    status=0
    curl -fsSL "$url" -o "$tmp/telvax.tar.gz" || status=$?
    if [ "$status" = 0 ]; then
      curl -fsSL "$url.sha256" -o "$tmp/sha256" || fail "could not download the checksum, $url.sha256"
      want="$(cut -d ' ' -f 1 "$tmp/sha256")"
      got="$(sha256_of "$tmp/telvax.tar.gz")"
      [ "$want" = "$got" ] || fail "the checksum does not match (expected $want, got $got); nothing was installed"
      mkdir "$tmp/bin"
      tar -xzf "$tmp/telvax.tar.gz" -C "$tmp/bin"
      installed="$("$tmp/bin/telvax" --version)" ||
        fail "the downloaded program does not run on this system (see above); nothing was installed.
Build from source instead:  cargo install --locked --git https://github.com/$repo telvax_cli telvax_pkg"
      mkdir -p "$prefix/bin"
      # A move replaces the file even while the old program runs (`telvax self update`).
      mv -f "$tmp/bin/telvax" "$tmp/bin/tvpm" "$prefix/bin/"
      echo "$asset" >"$prefix/bin/.telvax-install"
      echo "installed $installed to $prefix/bin"
      case ":$PATH:" in
        *":$prefix/bin:"*) ;;
        *)
          if [ -n "${TELVAX_NO_MODIFY_PATH:-}" ]; then
            echo "add it to PATH:  export PATH=\"$prefix/bin:\$PATH\""
          else
            add_to_path "$prefix/bin"
          fi
          ;;
      esac
      echo "check it with:  telvax --version"
      return 0
    fi
    # 22 is an answer of the server that is an error (no such file); anything else is the network.
    # (A `file://` mirror says 37.)
    [ "$status" = 22 ] || [ "$status" = 37 ] || fail "download failed (curl exit $status); try again"
    echo "no prebuilt binary for $target at $url, building from source" >&2
  fi

  command -v cargo >/dev/null 2>&1 || fail "install Rust first: https://rustup.rs"
  ref=""
  [ "$version" = latest ] || ref="--tag v$version"
  # shellcheck disable=SC2086 # `ref` is two words or none.
  cargo install --locked --git "https://github.com/$repo" $ref telvax_cli telvax_pkg
}

main "$@"
