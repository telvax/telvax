# Installs `telvax` and `tvpm` on Windows from a GitHub release.
# Usage:  irm https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.ps1 | iex
#         $env:TELVAX_VERSION = "1.0.0"       # optional: a specific version (default: the latest stable)
#         $env:TELVAX_LITE = "1"              # optional: ~10 MB build without SQL and Parquet
#         $env:TELVAX_HOME = "C:\telvax"      # optional: install into this folder's bin
#         $env:TELVAX_NO_MODIFY_PATH = "1"    # optional: do not change your PATH
#         $env:TELVAX_DOWNLOAD_BASE = "..."   # optional: a mirror of the releases page
$ErrorActionPreference = "Stop"

$repo = "telvax/telvax"
$method = if ($env:TELVAX_METHOD) { $env:TELVAX_METHOD.ToLowerInvariant() } else { "auto" }
if ($method -in @("winget", "scoop")) {
    if ($method -eq "winget") {
        winget install --id Telvax.Telvax -e
    } else {
        scoop bucket add telvax https://github.com/telvax/scoop-bucket
        scoop install telvax
    }
    return
}
$prefix = if ($env:TELVAX_HOME) { $env:TELVAX_HOME } else { Join-Path $env:USERPROFILE ".telvax" }
$bin = Join-Path $prefix "bin"
$target = "x86_64-pc-windows-msvc"
$releases = if ($env:TELVAX_DOWNLOAD_BASE) { $env:TELVAX_DOWNLOAD_BASE } else { "https://github.com/$repo/releases" }

$asset = if ($env:TELVAX_LITE) { "telvax-lite" } else { "telvax" }
# `latest` is the newest stable release: GitHub leaves the pre-releases out of it.
$from = if ($env:TELVAX_VERSION) { "download/v$($env:TELVAX_VERSION -replace '^v', '')" } else { "latest/download" }
$url = "$releases/$from/$asset-$target.zip"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "telvax-install-$([guid]::NewGuid())"
$zip = Join-Path $tmp "telvax.zip"
$unpacked = Join-Path $tmp "bin"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    Write-Host "downloading $url"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
    } catch {
        # The Windows build is experimental and the release does not wait for it: its files are added to the
        # release a few minutes after the release exists, and they are not added at all when that build fails.
        Write-Host "could not download $url"
        Write-Host "A new release gets its Windows files a few minutes later: try again. If it still fails,"
        Write-Host "build from source with: cargo install --locked --git https://github.com/$repo telvax_cli telvax_pkg"
        throw
    }
    $sum = Join-Path $tmp "sha256"
    Invoke-WebRequest -UseBasicParsing -Uri "$url.sha256" -OutFile $sum
    $want = ((Get-Content $sum -Raw).Trim() -split "\s+")[0]
    $got = (Get-FileHash -Algorithm SHA256 $zip).Hash
    if ($want -ne $got) { throw "the checksum does not match (expected $want, got $got); nothing was installed" }

    Expand-Archive -Path $zip -DestinationPath $unpacked -Force
    $installed = & (Join-Path $unpacked "telvax.exe") --version
    if ($LASTEXITCODE -ne 0) { throw "the downloaded program does not run on this system; nothing was installed" }

    New-Item -ItemType Directory -Force -Path $bin | Out-Null
    foreach ($name in "telvax.exe", "tvpm.exe", "telvaxup.exe") {
        if (-not (Test-Path (Join-Path $unpacked $name))) { continue }
        $there = Join-Path $bin $name
        # A program that is running cannot be overwritten, but it can be renamed (`telvax self update`).
        if (Test-Path $there) {
            Remove-Item "$there.old" -Force -ErrorAction SilentlyContinue
            Move-Item $there "$there.old" -Force
        }
        Move-Item (Join-Path $unpacked $name) $there -Force
        Remove-Item "$there.old" -Force -ErrorAction SilentlyContinue
    }
    Set-Content -Path (Join-Path $bin ".telvax-install") -Value $asset
if (Test-Path (Join-Path $bin "telvaxup.exe")) { & (Join-Path $bin "telvaxup.exe") shims }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}

Write-Host "installed $installed to $bin"
if (-not $env:TELVAX_NO_MODIFY_PATH) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (($userPath -split ";") -notcontains $bin) {
        [Environment]::SetEnvironmentVariable("Path", "$userPath;$bin", "User")
        Write-Host "added $bin to your PATH (open a new terminal)"
    }
}
Write-Host "check it with:  telvax --version"
