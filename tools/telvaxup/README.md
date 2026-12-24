# telvaxup

`telvaxup` is the version manager for Telvax (`telvax` and `tvpm`). It installs
prebuilt releases side by side and switches between them with shims on `PATH`.

## Commands

```sh
telvaxup install 1.0.5          # download, verify and install a release
telvaxup install 1.1.0-rc.2     # pre-releases work too (tag is always v<version>)
telvaxup use 1.0.5              # select an installed version
telvaxup use 1.1.0-rc.2
telvaxup list                   # installed versions, * marks the active one
telvaxup uninstall 1.0.5        # remove a version
telvaxup active                 # print the active version alone (for scripts)
telvaxup current                # print the active version and its bin directory
telvaxup shims                  # create/refresh the shims directory (no version required)
telvaxup self update [version]  # update the telvaxup binary itself
telvaxup self uninstall         # remove shims, active selection and PATH lines
telvaxup --help
telvaxup --version
```

`install` activates the newly installed version **only if no version is active yet**.
Otherwise it keeps the current selection and prints a `telvaxup use <version>`
hint. Pass `--use` to always activate the installed version, `--no-use` to never
activate it, and `--force` to replace an existing installation of that version.

`list` prints versions in ascending SemVer order, one line each:

```text
* 1.0.5       active
  1.1.0-rc.2  available
```

`available` means installed and ready for `use`. `uninstall` of the active version
switches to the highest remaining **stable** version (pre-releases sort below
releases); if no stable version remains, `active` is cleared with a warning.

## Layout

By default everything lives under `~/.telvaxup` (or `$TELVAXUP_HOME`):

```text
~/.telvaxup/
  active                     # selected version, e.g. "1.0.5\n"
  shims/                     # add this directory to PATH
    telvax, tvpm, telvaxup   # POSIX sh on Unix; .cmd/.bat on Windows
  versions/
    1.0.5/bin/{telvax,tvpm}
    1.1.0-rc.2/bin/{telvax,tvpm}
```

`telvax` and `tvpm` shims read `active` and `exec` the matching binary from
`versions/<version>/bin`. The `telvaxup` shim forwards directly to the real
`telvaxup` binary so `telvaxup --version` and `self` never shadow or recurse.
`telvaxup shims` creates or refreshes all shims without needing an installed
version, is idempotent, and never edits your shell startup file (external
installers such as `scripts/install-telvaxup.sh` can add `shims/` to `PATH`
themselves after calling it).

## Downloads

For `<version>` and detected `<target>`, `install` downloads
`<base>/download/v<version>/telvax-<target>.tar.gz` (`.zip` on Windows) and
`<url>.sha256`, verifies the SHA-256 before unpacking, and stages the version in
a temporary directory before renaming it into place. Existing binaries are
never overwritten in place; if a running version cannot be replaced, the error
tells you to stop the running process first. Supported targets:
`aarch64-apple-darwin`, `x86_64-apple-darwin`, `aarch64-unknown-linux-gnu`,
`x86_64-unknown-linux-gnu`, `x86_64-pc-windows-msvc`, `x86_64-pc-windows-gnu`.

## Environment

| Variable | Effect |
| --- | --- |
| `TELVAXUP_HOME` | Root directory (default `~/.telvaxup`). |
| `TELVAX_DOWNLOAD_BASE` | Mirror of `https://github.com/telvax/telvax/releases`; `file://` paths are also accepted. |
| `TELVAXUP_TARGET` | Override the detected target triple. |
| `TELVAXUP_LITE=1` | Download `telvax-lite-<target>` instead of `telvax-<target>` (`TELVAX_LITE=1` also works). |
| `TELVAXUP_NO_MODIFY_PATH=1` | Do not add `shims/` to the shell startup file; print the line to add instead (`TELVAX_NO_MODIFY_PATH=1` also works). |

## PATH behavior

On the first `install` or `use` (when `shims/` is not already on `PATH`),
`telvaxup` adds the shims directory once, following the style of
`scripts/install.sh`:

- zsh: `${ZDOTDIR:-$HOME}/.zshrc`
- bash: `~/.bash_profile` on macOS, `~/.bashrc` elsewhere
- fish: `${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/telvax.fish`
- other shells: `~/.profile`
- Windows: the `HKCU\Environment` user `PATH`

It checks both `PATH` and the startup file before appending, so duplicate lines
are never created (and `scripts/install.sh` / `scripts/install-telvaxup.sh`
recognize the same line), and records that setup was done in
`$TELVAXUP_HOME/.path-configured`. With `TELVAXUP_NO_MODIFY_PATH=1` nothing is
edited and the exact line to add is printed. `telvaxup shims` does not touch
`PATH`, leaving that to `scripts/install-telvaxup.sh`.

## Development

```sh
cargo check -p telvaxup
cargo test -p telvaxup
```
