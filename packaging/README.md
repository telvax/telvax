# Packaging

Every stable release makes these from its own files. What is not set up is skipped.

| Channel | Made by | To turn it on (once) |
|---|---|---|
| PyPI, `telvax-cli` | `scripts/build-wheels.py` | on PyPI, add a trusted publisher for the project `telvax-cli`: owner `telvax`, repository `telvax`, workflow `release.yml`, environment `pypi`; then set the repository variable `PYPI_PUBLISH` to `true` |
| Homebrew, `brew install telvax/tap/telvax` | `scripts/package-manifests.py` | create the public repository `telvax/homebrew-tap` and the secret `PACKAGES_TOKEN`, a token that can write to it |
| Scoop | the same | create the public repository `telvax/scoop-bucket`; the same token must write to it |
| PyPI, `telvax` (Python bindings and Jupyter kernel) | `pypi-python` in `release.yml`, built from `python/` with maturin | on PyPI, add a trusted publisher for the project `telvax`: owner `telvax`, repository `telvax`, workflow `release.yml`, environment `pypi`; then set the repository variable `PYPI_PUBLISH_BINDINGS` to `true` |
| winget | the same | by hand: send the files of the `package-manifests` artifact to `microsoft/winget-pkgs`, in `manifests/t/Telvax/Telvax/<version>/` |

Add a channel to `docs/guide/install.md` only after it works.

The bindings wheel takes its version from the release tag (`scripts/set-python-version.py`); `python/pyproject.toml` keeps `0.0.4` for local development.
