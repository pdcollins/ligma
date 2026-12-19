# Security Policy

## Supported Versions

**ligma** is currently in active pre-1.0 development on the `main` branch. Security fixes are applied to `main`.

## Reporting a Vulnerability

If you discover a security vulnerability (for example, path traversal in `.ligma-bundle` unpacking, LAN server API exposure, credential handling, or subprocess injection), please **do not** open a public issue with exploit details.

Instead, report it privately via GitHub's **Security Advisories** ("Report a vulnerability" under the repository's **Security** tab). Include:

- A clear description of the vulnerability and affected files/endpoints.
- Minimal reproduction steps or a proof-of-concept.
- Suggested remediation if you have one.

## Security Design Notes

- **Rust crate safety:** `#![forbid(unsafe_code)]` is enforced crate-wide.
- **Credentials:** Hugging Face tokens are stored in the OS keychain (`rune::credentials::Credentials::system()`) and never written to `config.json` or `project.json`.
- **LAN Server Mode:** Disabled by default and intended for trusted local networks (LAN/VPN). Do not expose port `47820` directly to the public internet without an authenticated reverse proxy or VPN tunnel (e.g., WireGuard / Tailscale).
- **Bundle Archives:** `.ligma-bundle` unpacking strictly rejects absolute paths, `..` traversal, and checksum mismatches.
