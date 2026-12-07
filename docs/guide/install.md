# Installing Telvax

Telvax is a command-line tool: two programs, `telvax` and `tvpm` (the package manager). It needs no other
software, and nothing opens when the installation ends.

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
adds that folder to your `PATH` in the startup file of your shell.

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
| Linux | x86_64, arm64 | glibc 2.35 or newer (Ubuntu 22.04, Debian 12). In 1.0.0: 2.39, and 2.43 for the full x86_64 build |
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

## Update and uninstall

```sh
telvax self update       # the latest stable release
telvax self uninstall    # removes the programs and the PATH line
```

`telvax self` is not in 1.0.0: there, run the install script again to update, and delete `~/.telvax` to remove.

## Other ways

* **Docker**, `linux/amd64` and `linux/arm64`:

  ```sh
  docker run --rm -v "$PWD:/work" -w /work ghcr.io/telvax/telvax run app.tvx main
  ```
* **By hand:** download the archive of your system from the
  [releases](https://github.com/telvax/telvax/releases), check it against its `.sha256` file and put the two
  programs in a folder of your `PATH`.
* **From source:** `cargo install --locked --git https://github.com/telvax/telvax telvax_cli telvax_pkg`.

## Next

Save this as `hello.tvx` and run `telvax run hello.tvx`:

```telvax
fn main():
    print("hello")
```

Then read [the tour](tour.md). For VS Code, each release has the extension as a `.vsix` file.
