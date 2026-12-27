# Security

To report a security vulnerability in **Riptide**, please use GitHub's private Security Advisory workflow on this repository rather than opening a public issue. Include the commit SHA (`git rev-parse --short HEAD`), macOS version, hardware, and steps to reproduce.

If a vulnerability originates in upstream Splash, please also notify upstream maintainers via [incoai/splash](https://github.com/incoai/splash).

## Deployment hardening

Riptide serves on `127.0.0.1` by default with authentication disabled. Before exposing the server beyond localhost:

- Set an API key with `SPLASH_API_KEY` or `--api-key` (enforced via `Authorization: Bearer` or `x-api-key`).
- Avoid `--allowed-origin '*'` unless authentication is enabled.
- Keep `SPLASH_CRASH_TRACE` disabled in production (`SPLASH_CRASH_TRACE=1` crash traces may include prompt/conversation data).
- Exposing an unauthenticated local inference server directly to untrusted networks is outside the threat model.
