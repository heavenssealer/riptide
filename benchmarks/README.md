# Riptide Verified Benchmarks (`Apple M1 Max, 64 GB`)

This directory stores the versioned, raw machine-verifiable benchmark artifacts from the **Hard Intelligence Gauntlet v4 (`H1–H8`, 100% Uncapped)** run on December 23, 2026 on an **Apple M1 Max** (`MacBookPro18,4`, Apple7 32-core GPU, 16-core ANE, 64 GB unified RAM, 400 GB/s).

## Files

- [`hard_gauntlet_v4_summary.json`](hard_gauntlet_v4_summary.json) — Complete per-task and aggregate scores, throughput, token counts, and historical baselines (`Dec 18` & `Dec 20` vs `Dec 23 v4 uncapped`).
- [`hard_muse_v4.json`](hard_muse_v4.json) — Full uncapped `H1–H8` completions & timings for **Muse-Glimmer-1.5-30B** on Riptide `main` (`a2009acb`, Meta QAT INT4 draft + ANE FFN, native `xhigh` reasoning, 131K ctx).
- [`hard_qwen4_v4.json`](hard_qwen4_v4.json) — Full uncapped `H1–H8` completions & timings for **Qwen4-35B-A3B (`Q4_K_M`)** on Riptide `main` (`a2009acb`, DFlash2 + ANE mixer, native `high` reasoning, 131K ctx).
- [`hard_mistral5_v4.json`](hard_mistral5_v4.json) — Full uncapped `H1–H8` completions & timings for **Mistral 5 Nano 95B-A7B (`MXFP4/Q8_0`)** on `ds4-mistral5` Pass 8 (`b39e422`, Lossless SoA `Q8_0` + Peak MMA + MTP, native `DS4_THINK_HIGH`, 131K ctx).

## Protocol

- **8 adversarial, executable tasks (`H1–H8`):**
  1. `H1`: 4-Service Incident Forensics & Exact Ledger Reconciliation
  2. `H2`: C11 Recursive-Descent Compiler + Bytecode VM (18 executable tests, `-Wall -Wextra -Werror`)
  3. `H3`: Cryptanalysis (CBC Padding Oracle + Unknown-Modulus LCG + Linear-Nonce ECDSA — 10 executable cases)
  4. `H4`: Hard Algorithms (Min-Cost Max-Flow + Linear-Time NFA Regex + Spreadsheet Engine)
  5. `H5`: 7-Bug Raft + WAL + Snapshot Engine Audit & Jepsen Fix
  6. `H6`: Bit-Level C2 Beacon Deobfuscation + CRC16 + Decryptor & Suricata Rules
  7. `H7`: Formal Math & Queueing (Markov Absorption + KKT Convex Optimization + CRT/Euler + Erlang-C)
  8. `H8`: Bi-Temporal Multi-Currency FX & Reversal Audit SQL (executed in SQLite)
- **Zero artificial caps:** No `--thinking-token-budget`, no draft restriction, `--max-context 131072`, `--max-tokens 120000`, `5400s` (1h30) hard timeout per task, native model default reasoning effort.
- **Strictly sequential execution:** Clean server stop + 15s cooldown between models; **24/24 tasks** completed with natural `stop=stop` (`1,002,242` total generated tokens, 0 timeouts, 0 crashes, 0 OOM).
