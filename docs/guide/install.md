# Installing Telvax

Telvax is a command-line tool: two programs, `telvax` and `tvpm` (the package manager), with `telvaxup` as an
optional version manager. It needs no other software, and nothing opens when the installation ends.

## macOS and Linux

Open a terminal and run:

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.sh | sh
```

Then open a new terminal and check:

```sh
telvax --version
```

The script downloads the latest stable release, checks its checksum, puts the programs in `~/.telvax/bin` and
adds that folder to your `PATH` in the startup file of your shell. It also installs `telvaxup` when the release
archive contains it.

> **macOS and Gatekeeper:** the programs are not signed with an Apple Developer ID, so macOS may stop the first
> run with "Apple could not verify that this app is free of malware". Open **System Settings → Privacy & Security**,
> find the message about `telvax` and choose **Open Anyway**. From a terminal the same thing is done with
> `xattr -d com.apple.quarantine ~/.telvax/bin/telvax ~/.telvax/bin/tvpm` (use the path of the programs you
> installed). This is Apple's signature check; the checksum checked by the install script is what guarantees the
> download is the one published in the release.

## Windows

In PowerShell:

```powershell
irm https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.ps1 | iex
```

Open a new terminal and run `telvax --version`. The Windows build is new: it is compiled and tested by CI, not
by hand, and has no native backend.

## What it runs on

| System | Processor | Needs |
|---|---|---|
| macOS | Apple silicon | macOS 11 or newer |
| macOS | Intel | macOS 10.12 or newer |
| Linux | x86_64, arm64 | glibc 2.35 or newer (Ubuntu 22.04, Debian 12+) |
| Windows | x86_64 | |

On another system the macOS and Linux script builds from source, which needs [Rust](https://rustup.rs).

## Options

Set these before the script runs:

| Variable | Effect |
|---|---|
| `TELVAX_LITE=1` | the build of about 10 MB, without SQL and Parquet (the full one is about 50 MB) |
| `TELVAX_HOME=dir` | install into `dir/bin` |
| `TELVAX_NO_MODIFY_PATH=1` | leave your `PATH` alone |

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.sh | TELVAX_LITE=1 sh
```

A specific version: `curl -fsSL .../install.sh | sh -s -- 1.0.0`, or `$env:TELVAX_VERSION = "1.0.0"` before the
PowerShell command.

## Choosing a channel with the installer

`scripts/install.sh` and `scripts/install.ps1` are the single entry point for all channels. By default they
install the self-contained release archive (no repository setup, works on every release). Set `TELVAX_METHOD`
to delegate to a native package manager instead:

| `TELVAX_METHOD` | Channel | Needs |
|---|---|---|
| `apt` | Debian / Ubuntu, via the Telvax APT repository | root (`sudo`) |
| `dnf` | Fedora / RHEL, via the Telvax DNF repository | root (`sudo`) |
| `pacman` | Arch Linux, via the Telvax repository | root (`sudo`) |
| `brew` | Homebrew | `brew` |
| `scoop` | Scoop | `scoop` |
| `winget` | winget | PowerShell |

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.sh | sudo TELVAX_METHOD=apt sh
```

On Windows, set `$env:TELVAX_METHOD = "winget"` (or `"scoop"`) before running `install.ps1`:

```powershell
$env:TELVAX_METHOD = "winget"; irm https://raw.githubusercontent.com/telvax/telvax/main/scripts/install.ps1 | iex
```

The `apt` and `dnf` methods run `scripts/apt-setup.sh` and `scripts/dnf-setup.sh` first. Those scripts, and the
`pacman` method, require the hosted Linux package repository described below to be published.

## Native Linux packages (APT, DNF, Arch)

Each release builds native packages from its official tarballs (after checking each `.sha256`), for both x86_64
and arm64:

| Package | Systems | Installs | Dependency |
|---|---|---|---|
| `.deb` | Debian 12+, Ubuntu 22.04+ (`amd64`, `arm64`) | `/usr/bin/telvax`, `/usr/bin/tvpm`, `/usr/share/doc/telvax/copyright` | `libc6 >= 2.35` |
| `.rpm` | Fedora, RHEL and compatible (`x86_64`, `aarch64`) | `/usr/bin/telvax`, `/usr/bin/tvpm` | `glibc >= 2.35` |
| `.pkg.tar.zst` | Arch Linux (`x86_64`, `aarch64`) | `/usr/bin/telvax`, `/usr/bin/tvpm` | `glibc>=2.35` |

The `.deb`, `.rpm`, `.pkg.tar.zst`, `PKGBUILD` and repository setup snippet are attached to every release, so they
can be installed directly with `dpkg -i`, `rpm -i` or `pacman -U` even before the hosted repositories exist.

The release workflow also writes the repository metadata — APT `Packages.gz` and `Release`, DNF `repodata`
(`repomd.xml` and `primary.xml.gz`) and the Arch `telvax.db.tar.gz` — for a static repository served at
`https://telvax.github.io/packages/` (the `gh-pages` branch of `telvax/packages`), following the same pattern as
[the registry](https://telvax.github.io/registry). **This hosted channel is not live until the maintainer creates
the public `telvax/packages` repository with GitHub Pages enabled on `gh-pages` and sets the `PACKAGES_TOKEN`
secret** (a token that can push to it). Stable releases then publish the repository automatically; pre-releases
only attach the package files. Until that setup is done, the setup scripts below stop with a clear message and
leave no repository configured.

**Debian / Ubuntu:**

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/apt-setup.sh | sudo sh
sudo apt-get install -y telvax
```

**Fedora / RHEL:**

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/dnf-setup.sh | sudo sh
sudo dnf install -y telvax
```

**Arch Linux:** add the repository to `/etc/pacman.conf` and install:

```ini
[telvax]
Server = https://telvax.github.io/packages/
SigLevel = Never
```

```sh
sudo pacman -Sy telvax
```

Alternatively, `curl -fsSL https://telvax.github.io/packages/install-telvax.sh | sudo sh` configures whichever of
APT, DNF or pacman is present. The static repository layout is:

| Channel | Configuration | Base URL |
|---|---|---|
| APT | `deb [signed-by=/usr/share/keyrings/telvax-archive-keyring.gpg] https://telvax.github.io/packages/ stable main` | `https://telvax.github.io/packages/` |
| DNF | `/etc/yum.repos.d/telvax.repo` with `baseurl=https://telvax.github.io/packages/`, `gpgcheck=1`, `gpgkey=https://telvax.github.io/packages/KEY.gpg` | `https://telvax.github.io/packages/` |
| Arch | `[telvax] Server = https://telvax.github.io/packages/` | `https://telvax.github.io/packages/` |

**Signing:** when the repository secret `PACKAGES_GPG_KEY` (an ASCII-armored private key, with optional
`PACKAGES_GPG_PASSPHRASE`) is set, the workflow exports `KEY.gpg` and signs the APT `InRelease`/`Release.gpg`,
the DNF `repodata/repomd.xml.asc` and the Arch `telvax.db.sig`. The setup scripts then download and verify the
key automatically (`signed-by=`, `gpgcheck=1`, `pacman-key` + `SigLevel = Required`). **Without that secret the
repository is unsigned**: `apt-setup.sh` uses `[trusted=yes]`, `dnf-setup.sh` writes `gpgcheck=0` and the Arch
snippet uses `SigLevel = Never`, so integrity relies on HTTPS alone. Configure `PACKAGES_GPG_KEY` before
publishing the repository if you want signature verification.

**Alpine:** `.apk` packages are not generated yet; use the release archive or build from source on Alpine.

## Version manager (`telvaxup`)

`telvaxup` installs and switches between Telvax releases. It is included in the release archives installed by
`install.sh` and `install.ps1`, and can also be installed on its own:

```sh
curl -fsSL https://raw.githubusercontent.com/telvax/telvax/main/scripts/install-telvaxup.sh | sh
```

On Windows, in PowerShell:

```powershell
irm https://raw.githubusercontent.com/telvax/telvax/main/scripts/install-telvaxup.ps1 | iex
```

These one-liners download `telvaxup-<target>.tar.gz` (or `.zip` on Windows) and check its `.sha256` from the
latest release, falling back to `cargo install --locked --git https://github.com/telvax/telvax telvaxup` when no
archive exists. They put `telvaxup` in `~/.telvaxup/bin` and `~/.telvaxup/shims` on your `PATH` (override the
root with `TELVAXUP_HOME`, skip the `PATH` edit with `TELVAXUP_NO_MODIFY_PATH=1`).

```sh
telvaxup install 1.1.0         # download and install a release (--use activates it, --no-use does not)
telvaxup use 1.1.0             # select an installed version
telvaxup list                  # list installed versions (* marks the active one)
telvaxup uninstall 1.1.0       # remove an installed version
```

`telvaxup active`, `telvaxup current`, `telvaxup shims` and `telvaxup self update` are also available; run
`telvaxup --help` for the full list. Pre-releases such as `1.1.0-rc.2` are supported.

## CLI shortcuts

The `telvax` command includes shortcuts for the everyday project and toolchain operations:

| Command | What it does |
|---|---|
| `telvax new <name>` | create a project (`--lib`, `--template lib\|job\|service`), delegates to `tvpm new` |
| `telvax init` | initialize a project in the current directory (`tvpm init`) |
| `telvax add <name>[@req]` | add a dependency (`tvpm add`) |
| `telvax publish` | publish this package (`tvpm publish`) |
| `telvax upgrade [version]` | update the compiler (`telvaxup` or `telvax self`) |
| `telvax env [list\|use\|install\|uninstall\|active] [version]` | manage installed compiler versions (`telvaxup`) |
| `telvax doctor` | report what this build can do and how it is set up |

## Optional native capabilities

The normal `telvax` binary is small: it does not carry ONNX Runtime. If a program uses `std.onnx`, install the
capability once, with `tvpm`:

```sh
tvpm install onnx-runtime          # the version that matches your telvax binary, for your platform
tvpm caps                          # list installed capabilities and their versions
tvpm remove onnx-runtime
```

The library goes to `~/.telvax/caps/<target>/<name>-<version>/`. Set `TELVAX_CAP_PATH` to put capabilities somewhere
else (the executable looks there first). Each artifact is downloaded over HTTPS from the official release and checked
against its `.sha256`; a capability for another platform, or built for another ONNX Runtime minor version, is refused
with both versions named. See [the CLI reference](../reference/cli.md#native-capabilities) and
[running models](models.md).

> **Deprecated:** the separate `telvax-onnx` static build is a transitional asset, kept for one release and then
> removed. Do not use it for new installs: install the normal `telvax` binary above and run
> `tvpm install onnx-runtime`. The `telvax-onnx-*` assets and the `<version>-onnx` image remain during the transition.
> See [the transitional static build](models.md#the-transitional-static-build).

## Update and uninstall

```sh
telvax self update       # the latest stable release
telvax self uninstall    # removes the programs and the PATH line
```

`telvax self` is not in 1.0.0: there, run the install script again to update, and delete `~/.telvax` to remove.
For a native package, use your package manager (`apt upgrade`, `dnf upgrade`, `pacman -Syu`) or `telvaxup` instead.

## Other ways

* **Homebrew**, on macOS and Linux:

  ```sh
  brew install telvax/tap/telvax
  ```

  The formula is generated from each release, with the checksum of the archive for your system. Upgrade it with
  `brew upgrade telvax`.

* **Scoop**, on Windows:

  ```powershell
  scoop bucket add telvax https://github.com/telvax/scoop-bucket
  scoop install telvax
  ```

* **winget**, on Windows:

  ```powershell
  winget install Telvax.Telvax
  ```

  Upgrade it with `winget upgrade Telvax.Telvax`.

These three channels are published from the release: the release workflow writes the formula, the bucket and the
winget manifests with that version and the checksums of its archives. The Homebrew tap and the Scoop bucket are
pushed when the maintainer enables `PACKAGES_TOKEN`; the winget manifests are sent to `microsoft/winget-pkgs`
by hand. Until a channel has published its first version, use the install script or the archive above.

* **Docker**, `linux/amd64` and `linux/arm64`:

  ```sh
  docker run --rm -v "$PWD:/work" -w /work ghcr.io/telvax/telvax run app.tvx main
  ```
* **By hand:** download the archive of your system from the
  [releases](https://github.com/telvax/telvax/releases), check it against its `.sha256` file and put the two
  programs in a folder of your `PATH`.
* **From source:** `cargo install --locked --git https://github.com/telvax/telvax telvax_cli telvax_pkg`.
* **pip / uv**, on macOS, Linux and Windows. The `telvax-cli` package on PyPI holds the native programs: no
  Python code runs, and the wheel for your system is built from that system's release archive.

  ```sh
  uv tool install telvax-cli      # or: pipx install telvax-cli
  telvax --version
  ```

  Upgrade with `uv tool upgrade telvax-cli`, remove with `uv tool uninstall telvax-cli`. To call Telvax from
  Python or use it in Jupyter, install the `telvax` package instead; see [running models](models.md).

## Next

Save this as `hello.tvx` and run `telvax run hello.tvx`:

```telvax
fn main():
    print("hello")
```

Then read [the tour](tour.md). For VS Code, each release has the extension as a `.vsix` file.
