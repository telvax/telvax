#!/bin/sh
# Cuts an -rc.N tag from a ref (default: pre-release) so release.yml builds and publishes it as a
# pre-release. Usage: scripts/cut-prerelease.sh <version> [ref]
set -eu

V=${1:?usage: scripts/cut-prerelease.sh <version> [ref]}
REF=${2:-pre-release}

case "$V" in
  *-rc.*) ;;
  *) echo "error: version must end in -rc.N (for example 1.1.0-rc.1)" >&2; exit 1 ;;
esac

git fetch --quiet origin "$REF"
if git rev-parse "refs/tags/v$V" >/dev/null 2>&1; then
  echo "error: tag v$V already exists" >&2
  exit 1
fi

git tag -a "v$V" -m "Telvax $V pre-release" "origin/$REF"
git push origin "v$V"
echo "cut v$V from origin/$REF; release.yml will publish it as a pre-release"
