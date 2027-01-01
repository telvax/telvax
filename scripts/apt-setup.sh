#!/bin/sh
# Configures the official Telvax APT repository. Idempotent; needs root.
# Usage: curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/apt-setup.sh | sudo sh
#
# TELVAX_PACKAGES_URL overrides the base URL (default: https://telvax.github.io/packages).
set -eu

base="${TELVAX_PACKAGES_URL:-https://telvax.github.io/packages}"
base="${base%/}"
keyring=/usr/share/keyrings/telvax-archive-keyring.gpg
list=/etc/apt/sources.list.d/telvax.list

fail() {
  echo "error: $*" >&2
  exit 1
}

[ "$(id -u)" = 0 ] || fail "apt-setup.sh needs root: run it with sudo"
command -v curl >/dev/null 2>&1 || fail "curl is needed"
command -v apt-get >/dev/null 2>&1 || fail "apt-get is not available"

# Do not leave a broken source behind when the channel has not been published yet.
curl -fsSI "$base/dists/stable/Release" >/dev/null 2>&1 ||
  fail "the Telvax APT repository ($base) is not published yet; see docs/guide/install.md"

tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
signed=0
if curl -fsSL "$base/KEY.gpg" -o "$tmp" 2>/dev/null && [ -s "$tmp" ]; then
  command -v gpg >/dev/null 2>&1 || fail "gpg is needed to dearmor the Telvax key"
  install -d -m 755 /usr/share/keyrings
  if head -n 1 "$tmp" | grep -q 'BEGIN PGP'; then
    gpg --dearmor --yes --output "$tmp.dearmored" "$tmp"
    install -m 644 "$tmp.dearmored" "$keyring"
    rm -f "$tmp.dearmored"
  else
    install -m 644 "$tmp" "$keyring"
  fi
  signed=1
else
  echo "warning: $base has no published signing key; using [trusted=yes]" >&2
  echo "         set the PACKAGES_GPG_KEY secret in the release workflow to enable signing" >&2
fi

install -d -m 755 /etc/apt/sources.list.d
if [ "$signed" = 1 ]; then
  printf 'deb [signed-by=%s] %s/ stable main\n' "$keyring" "$base" >"$list"
else
  printf 'deb [trusted=yes] %s/ stable main\n' "$base" >"$list"
fi
chmod 644 "$list"
apt-get update
echo "Telvax APT repository configured ($base); install with: apt-get install -y telvax"
