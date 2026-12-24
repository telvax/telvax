# Installs `telvaxup`, the Telvax version manager, on Windows from a GitHub release.
# Usage:  irm https://raw.githubusercontent.com/telvax/telvax/main/scripts/install-telvaxup.ps1 | iex
#         $env:TELVAXUP_HOME = "C:\telvaxup"   # optional
#         $env:TELVAXUP_NO_MODIFY_PATH = "1"   # optional
#         $env:TELVAX_DOWNLOAD_BASE = "..."    # optional mirror
$ErrorActionPreference = "Stop"
$repo = "telvax/telvax"
$prefix = if ($env:TELVAXUP_HOME) { $env:TELVAXUP_HOME } else { Join-Path $env:USERPROFILE ".telvaxup" }
$bin = Join-Path $prefix "bin"
$shims = Join-Path $prefix "shims"
$target = "x86_64-pc-windows-msvc"
$releases = if ($env:TELVAX_DOWNLOAD_BASE) { $env:TELVAX_DOWNLOAD_BASE } else { "https://github.com/$repo/releases" }
$url = "$releases/latest/download/telvaxup-$target.zip"
$tmp = Join-Path ([System.IO.Path]::GetTempPath()) "telvaxup-install-$([guid]::NewGuid())"
$zip = Join-Path $tmp "telvaxup.zip"
$unpacked = Join-Path $tmp "bin"
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    try {
        Write-Host "downloading $url"
        Invoke-WebRequest -UseBasicParsing -Uri $url -OutFile $zip
    } catch {
        Write-Host "no telvaxup archive at $url; building from source with cargo"
        New-Item -ItemType Directory -Force -Path $bin | Out-Null
        & cargo install --locked --git "https://github.com/$repo" telvaxup --root $prefix
        if ($LASTEXITCODE -ne 0) { throw "could not build telvaxup from source" }
    }
    if (Test-Path $zip) {
        $sum = Join-Path $tmp "sha256"
        Invoke-WebRequest -UseBasicParsing -Uri "$url.sha256" -OutFile $sum
        $want = ((Get-Content $sum -Raw).Trim() -split "\s+")[0]
        $got = (Get-FileHash -Algorithm SHA256 $zip).Hash
        if ($want -ne $got) { throw "the checksum does not match; nothing was installed" }
        Expand-Archive -Path $zip -DestinationPath $unpacked -Force
        New-Item -ItemType Directory -Force -Path $bin | Out-Null
        $there = Join-Path $bin "telvaxup.exe"
        if (Test-Path $there) {
            Remove-Item "$there.old" -Force -ErrorAction SilentlyContinue
            Move-Item $there "$there.old" -Force
        }
        Move-Item (Join-Path $unpacked "telvaxup.exe") $there -Force
        Remove-Item "$there.old" -Force -ErrorAction SilentlyContinue
        Write-Host "installed telvaxup to $bin"
    }
} finally {
    Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
& (Join-Path $bin "telvaxup.exe") shims
if (-not $env:TELVAXUP_NO_MODIFY_PATH) {
    $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
    if (($userPath -split ";") -notcontains $shims) {
        [Environment]::SetEnvironmentVariable("Path", "$userPath;$shims", "User")
        Write-Host "added $shims to your PATH (open a new terminal)"
    }
}
Write-Host "check it with:  telvaxup --help"
