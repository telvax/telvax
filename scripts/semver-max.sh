#!/bin/sh
# Prints the highest of the versions on its input (one per line, with or without a leading `v`), by
# SemVer precedence: a pre-release is below its release (1.0.0-rc.2 < 1.0.0), and its identifiers
# compare one by one, numbers as numbers (rc.2 < rc.10) and below words. Lines that are not
# MAJOR.MINOR.PATCH[-PRE] are skipped. The line is printed as it was given, `v` included.
#   git tag -l 'v[0-9]*' | scripts/semver-max.sh
set -eu
awk '
  function cmp_pre(a, b,    na, nb, x, y, i, n) {
    # "" is a release, above any pre-release.
    if (a == b) return 0
    if (a == "") return 1
    if (b == "") return -1
    na = split(a, x, "."); nb = split(b, y, ".")
    n = na < nb ? na : nb
    for (i = 1; i <= n; i++) {
      if (x[i] == y[i]) continue
      if (x[i] ~ /^[0-9]+$/ && y[i] ~ /^[0-9]+$/) return (x[i] + 0 < y[i] + 0) ? -1 : 1
      if (x[i] ~ /^[0-9]+$/) return -1
      if (y[i] ~ /^[0-9]+$/) return 1
      return (x[i] < y[i]) ? -1 : 1
    }
    return (na < nb) ? -1 : (na > nb ? 1 : 0)
  }
  {
    v = $0
    sub(/^v/, "", v)
    if (v !~ /^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$/) next
    pre = ""
    if (index(v, "-")) { pre = substr(v, index(v, "-") + 1); v = substr(v, 1, index(v, "-") - 1) }
    split(v, c, ".")
    if (best == "") { better = 1 }
    else if (c[1] + 0 != bc[1] + 0) better = (c[1] + 0 > bc[1] + 0)
    else if (c[2] + 0 != bc[2] + 0) better = (c[2] + 0 > bc[2] + 0)
    else if (c[3] + 0 != bc[3] + 0) better = (c[3] + 0 > bc[3] + 0)
    else better = (cmp_pre(pre, bpre) > 0)
    if (better) { best = $0; bc[1] = c[1]; bc[2] = c[2]; bc[3] = c[3]; bpre = pre }
  }
  END { if (best != "") print best }
'
