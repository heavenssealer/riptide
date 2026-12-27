# Contributing to Riptide

Issues and pull requests are welcome: bugs, Apple Silicon kernel optimizations, model requests, and questions about running Riptide on your Mac. When opening an issue, include the commit SHA (`git rev-parse --short HEAD`), Mac chip, macOS version, and model configuration.

Open pull requests against `main`. For larger architectural changes, open an issue first to align on design and parity verification. Describe in the pull request what changed, before/after benchmark timings, and how you verified it: `make check` runs source, CPU, Metal, and Python checks without requiring model weights; real-model validation steps are documented in [docs/validate.md](docs/validate.md).

See [AGENTS.md](AGENTS.md) and [docs/README.md](docs/README.md) for engineering invariants, building from source, configuration, the HTTP API, supported models, internals, and the test suite.

## Engineering rules

- **Zero accuracy regression:** Every default optimization must be bit-exact or verified within strict parity against the GPU reference (`teacher-logits`, `muse-glimmer-target`, and unit suites).
- **Clean and general:** One rule for every case; avoid special-case hacks and delete superseded code paths cleanly.
- **Measure before and after:** Fixed rules with measured feedback first; every optimization must demonstrate a verified A/B gain.
- **Tests assert behaviour, not implementation.**
- **Five layers, each depending only on those below it:** frontend (`server/`, `splash`, `install/`, `app/`) → engine (`runtime/engine/`) → model (`runtime/model/`) → ops (`runtime/ops/`) → kernels (`runtime/metal/`, `*.metal`). `make architecture-check` enforces these boundaries.
