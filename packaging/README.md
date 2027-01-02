# Packaging

Every stable release makes these from its own files. What is not set up is skipped.

| Channel | Made by | To turn it on (once) |
|---|---|---|
| PyPI, `telvax-cli` | `scripts/build-wheels.py` | on PyPI, add a trusted publisher for the project `telvax-cli`: owner `telvax`, repository `telvax`, workflow `release.yml`, environment `pypi`; then set the repository variable `PYPI_PUBLISH` to `true` |
| Homebrew, `brew install telvax/tap/telvax` | `scripts/package-manifests.py` | create the public repository `telvax/homebrew-tap` and the secret `PACKAGES_TOKEN`, a token that can write to it (same token used by the Linux repositories) |
| Scoop | the same | create the public repository `telvax/scoop-bucket`; the same token must write to it |
| PyPI, `telvax` (Python bindings and Jupyter kernel) | `pypi-python` in `release.yml`, built from `python/` with maturin | on PyPI, add a trusted publisher for the project `telvax`: owner `telvax`, repository `telvax`, workflow `release.yml`, environment `pypi`; then set the repository variable `PYPI_PUBLISH_BINDINGS` to `true` |
| winget | the same | by hand: send the files of the `package-manifests` artifact to `microsoft/winget-pkgs`, in `manifests/t/Telvax/Telvax/<version>/` |
| APT, DNF and Arch, `.deb`/`.rpm`/`.pkg.tar.zst` | `scripts/package-linux.py` and `linux-packages` in `release.yml` | the public repository `telvax/packages` with GitHub Pages from `gh-pages` (created) and the secret `PACKAGES_TOKEN` with push access to it; `PACKAGES_GPG_KEY` (and optional `PACKAGES_GPG_PASSPHRASE`) adds signed repositories |
| `telvaxup-<target>` assets | `build`, `build-windows` and `publish` in `release.yml` (`-p telvaxup`) | on by default with each release; also included in `telvax-<target>` and `telvax-lite-<target>` archives so `install.sh`/`install.ps1` install it |

`docs/guide/install.md` documents every channel with its current availability status; a channel that still needs
a token or manual publication is described as such there.

`PYPI_PUBLISH` and `PYPI_PUBLISH_BINDINGS` are repository **variables**, not secrets: the value is a boolean flag,
and GitHub does not expose the `secrets` context to a job-level `if:`. The credential is the OIDC token PyPI issues
to the trusted publisher; no PyPI password is kept in the repository. `PACKAGES_TOKEN`, on the other hand, is a
secret because it is a credential used inside a step.

`python3 scripts/test-packaging.py` checks the wheels and the generated manifests, and `python3 scripts/test-package-linux.py` checks the native Linux packages and repository metadata, without publishing anything.
Once the flag is set, the next stable release publishes the wheels; `uv tool install telvax-cli` and
`uv tool upgrade telvax-cli` are the end-to-end check. The user-facing instructions then belong in
`docs/guide/install.md`.

The bindings wheel takes its version from the release tag (`scripts/set-python-version.py`); `python/pyproject.toml` keeps `0.0.4` for local development.
