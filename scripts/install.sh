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

# Delegates to a native package manager when the caller asks for one explicitly (`TELVAX_METHOD`).
# The default remains the self-contained archive install, which needs no repository setup.
native_install() {
  method="$1"
  version="$2"
  case "$method" in
    apt)
      command -v apt-get >/dev/null 2>&1 || fail "apt-get is not available"
      [ "$(id -u)" = 0 ] || fail "apt needs root: run this with sudo"
      curl -fsSL "https://raw.githubusercontent.com/$repo/main/scripts/apt-setup.sh" | sh
      if [ "$version" = latest ]; then
        apt-get install -y telvax
      else
        apt-get install -y "telvax=$version"
      fi
      ;;
    dnf)
      command -v dnf >/dev/null 2>&1 || fail "dnf is not available"
      [ "$(id -u)" = 0 ] || fail "dnf needs root: run this with sudo"
      curl -fsSL "https://raw.githubusercontent.com/$repo/main/scripts/dnf-setup.sh" | sh
      if [ "$version" = latest ]; then
        dnf install -y telvax
      else
        dnf install -y "telvax-$version"
      fi
      ;;
    pacman)
      command -v pacman >/dev/null 2>&1 || fail "pacman is not available"
      [ "$(id -u)" = 0 ] || fail "pacman needs root: run this with sudo"
      echo "see https://github.com/telvax/telvax#arch-linux to add the Telvax repository, then: pacman -S telvax"
      pacman -S --noconfirm telvax
      ;;
    brew)
      command -v brew >/dev/null 2>&1 || fail "brew is not available (https://brew.sh)"
      brew install telvax/tap/telvax
      ;;
    scoop)
      command -v scoop >/dev/null 2>&1 || fail "scoop is not available (https://scoop.sh)"
      scoop bucket add telvax https://github.com/telvax/scoop-bucket
      scoop install telvax
      ;;
    winget)
      command -v winget >/dev/null 2>&1 || fail "winget is not available on this shell; use PowerShell"
      winget install --id Telvax.Telvax -e
      ;;
  esac
}

# The whole script is in a function, so a download cut in the middle runs nothing.
main() {
  version="${1:-latest}"
  version="${version#v}"
  method="${TELVAX_METHOD:-auto}"
  case "$method" in
    apt|dnf|pacman|brew|scoop|winget)
      native_install "$method" "$version"
      return $?
      ;;
    auto|archive|source) ;;
    *) fail "unknown TELVAX_METHOD `$method` (use apt, dnf, pacman, brew, scoop, winget, archive or source)" ;;
  esac
  prefix="${TELVAX_HOME:-$HOME/.telvax}"
  releases="${TELVAX_DOWNLOAD_BASE:-https://github.com/$repo/releases}"
  asset=telvax
  [ -n "${TELVAX_LITE:-}" ] && asset=telvax-lite

  ext=tar.gz
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) target="aarch64-apple-darwin" ;;
    Darwin-x86_64) target="x86_64-apple-darwin" ;;
    Linux-aarch64 | Linux-arm64) target="aarch64-unknown-linux-gnu" ;;
    Linux-x86_64) target="x86_64-unknown-linux-gnu" ;;
    # MSYS2, Git Bash and Cygwin identify as MINGW*/MSYS*/CYGWIN* with a Windows version in `uname -s`.
    # They can run the GNU build, which needs no MSVC runtime or DLL toolchain on the user's machine.
    MINGW64_NT-*-x86_64 | MSYS_NT-*-x86_64 | CYGWIN_NT-*-x86_64)
      target="x86_64-pc-windows-gnu"
      ext=zip
      ;;
    *) target="" ;;
  esac

  if [ -n "$target" ] && command -v curl >/dev/null 2>&1; then
    # `latest` is the newest stable release: GitHub leaves the pre-releases out of it.
    if [ "$version" = latest ]; then
      url="$releases/latest/download/$asset-$target.$ext"
    else
      url="$releases/download/v$version/$asset-$target.$ext"
    fi
    tmp="$(mktemp -d)"
    trap 'rm -rf "$tmp"' EXIT
    echo "downloading $url"
    status=0
    curl -fsSL "$url" -o "$tmp/telvax.$ext" || status=$?
    if [ "$status" = 0 ]; then
      curl -fsSL "$url.sha256" -o "$tmp/sha256" || fail "could not download the checksum, $url.sha256"
      want="$(cut -d ' ' -f 1 "$tmp/sha256")"
      got="$(sha256_of "$tmp/telvax.$ext")"
      [ "$want" = "$got" ] || fail "the checksum does not match (expected $want, got $got); nothing was installed"
      mkdir "$tmp/bin"
      if [ "$ext" = zip ]; then
        command -v unzip >/dev/null 2>&1 ||
          fail "unzip is needed to install the Windows build; install it with: pacman -S unzip"
        unzip -q "$tmp/telvax.zip" -d "$tmp/bin" || fail "could not extract $tmp/telvax.zip"
      else
        tar -xzf "$tmp/telvax.tar.gz" -C "$tmp/bin"
      fi
      suffix=
      case "$target" in *-windows-*) suffix=.exe ;; esac
      installed="$("$tmp/bin/telvax$suffix" --version)" ||
        fail "the downloaded program does not run on this system (see above); nothing was installed.
Build from source instead:  cargo install --locked --git https://github.com/$repo telvax_cli telvax_pkg"
      mkdir -p "$prefix/bin"
      # A move replaces the file even while the old program runs (`telvax self update`).
      mv -f "$tmp/bin/telvax$suffix" "$tmp/bin/tvpm$suffix" "$prefix/bin/"
      if [ -f "$tmp/bin/telvaxup$suffix" ]; then
        mv -f "$tmp/bin/telvaxup$suffix" "$prefix/bin/"
        "$prefix/bin/telvaxup$suffix" shims || true
        case ":$PATH:" in
          *":$prefix/shims:"*) ;;
          *) [ -n "${TELVAX_NO_MODIFY_PATH:-}" ] || add_to_path "$prefix/shims" ;;
        esac
      fi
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
