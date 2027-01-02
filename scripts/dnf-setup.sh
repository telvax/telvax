#!/bin/sh
# Configures the official Telvax DNF repository. Idempotent; needs root.
# Usage: curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/dnf-setup.sh | sudo sh
#
# TELVAX_PACKAGES_URL overrides the base URL (default: https://telvax.github.io/packages).
set -eu

base="${TELVAX_PACKAGES_URL:-https://telvax.github.io/packages}"
base="${base%/}"
repo=/etc/yum.repos.d/telvax.repo

fail() {
  echo "error: $*" >&2
  exit 1
}

[ "$(id -u)" = 0 ] || fail "dnf-setup.sh needs root: run it with sudo"
command -v curl >/dev/null 2>&1 || fail "curl is needed"
command -v dnf >/dev/null 2>&1 || fail "dnf is not available"

# Do not leave a broken repository behind when the channel has not been published yet.
curl -fsSI "$base/repodata/repomd.xml" >/dev/null 2>&1 ||
  fail "the Telvax DNF repository ($base) is not published yet; see docs/guide/install.md"

install -d -m 755 /etc/yum.repos.d
if curl -fsSI "$base/KEY.gpg" >/dev/null 2>&1; then
  cat >"$repo" <<EOF
[telvax]
name=Telvax
baseurl=$base/
enabled=1
gpgcheck=1
gpgkey=$base/KEY.gpg
EOF
else
  echo "warning: $base has no published signing key; using gpgcheck=0" >&2
  echo "         set the PACKAGES_GPG_KEY secret in the release workflow to enable signing" >&2
  cat >"$repo" <<EOF
[telvax]
name=Telvax
baseurl=$base/
enabled=1
gpgcheck=0
EOF
fi
chmod 644 "$repo"
dnf clean expire-cache >/dev/null 2>&1 || true
echo "Telvax DNF repository configured ($base); install with: dnf install -y telvax"
