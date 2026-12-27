# Riptide documentation

Riptide builds on upstream [Splash `1.9.1`](https://github.com/incoai/splash)
and [`paperniuk/splash` `1.9.1-m1`](https://github.com/paperniuk/splash) with
Apple7/Apple8 (M1/M2) Metal 4.0 and hybrid GPU + ANE optimizations. The CLI
wrapper (`./splash`), native binary (`build/splash`), and `SPLASH_*`
environment variables keep their upstream names for compatibility.

Start with the Riptide-specific overviews, then use the shared Splash reference
documents below:

- [README](../README.md): project overview, verified Apple M1 Max benchmarks,
  building from source, launchers, and runtime controls.
- [AGENTS.md](../AGENTS.md): engineering invariants, architecture map,
  verification gates, and Apple7 optimization playbook.
- [Benchmarks](../benchmarks/README.md): Hard Intelligence Gauntlet v4
  methodology and raw JSON results.

### Reference guides

- [Server](server.md): building and running the `./splash` CLI, server options,
  where models are kept, API model aliases, reasoning and thinking settings,
  agent launchers, and upgrading.
- [API](api.md): the endpoints, request fields and limits, sampling, streaming,
  tool calls, structured output, images and PDFs, status and errors.
- [Models](models.md): the model formats supported, drafts, vision, chat
  templates, local model files and Splash packages.
- [Internals](internals.md): the code's boundaries, installation, weight
  loading, kernels, sparse attention, Neural Engine prefill, host steps,
  residency, admission and eviction, sliding windows, the disk tier, the native
  protocol, and failures.
- [Validate](validate.md): the checks, the release check and local benchmarks.
- [Package](package.md): the release archive and bottle, the desktop app, its
  updates and releases, and private test releases.
- [Performance](performance.md): upstream Splash benchmark measurements and
  methodology (see [README](../README.md) and [Benchmarks](../benchmarks/README.md)
  for Riptide M1 Max measurements).
- [Quants](quants.md): choosing a quant by memory, closeness to bf16 and
  speed, with measurements per model.

Building from source needs Apple Silicon with macOS 26.4+, Xcode 26 or newer,
Python 3.12–3.14, and a Metal 4 compiler with `uint4b_format` tensor support.
The macOS 26.2 SDK can compile the host code, but Xcode 26.2's default Metal
component cannot compile the kernels; select a newer Metal toolchain when
using that SDK. Packaged users need none of these development tools.
