# Hugging Face Hub & Auth (`huggingface_hub`)

Status: **planned** (not wired in code yet). Used to authenticate users and pull FLUX, WAN, and GGUF prompt-expansion models.

## Install (Python worker `.venv`)

```sh
pip install -U "huggingface_hub[cli]"
```

## CLI quick commands

```sh
hf auth login                       # interactive login (saves to $HF_HOME/token)
hf auth whoami                      # verify active user
hf download <org>/<repo>            # pull model snapshot to cache
hf download <org>/<repo> --token "$HF_TOKEN"
```

## Desktop auth strategy (ligma)

1. **v1 (simplest): User Access Token**
   - User creates a fine-grained read token at `huggingface.co/settings/tokens` and pastes it into ligma.
   - Store in OS keychain via Rune's `rune::credentials::Credentials::system()` (macOS Keychain / Linux Secret Service; auto-uses in-memory store in headless runs).
   - **Never** call `Credentials` on the UI thread (blocks / may prompt); call inside `rune::task::spawn` or `Latest::request`.
   - Pass token to the Python worker via `HF_TOKEN` env var or JSONL stdin — **never** as a CLI arg (avoids leaking in `ps`).
2. **v2 (best UX): OAuth 2.0 + PKCE (Public App)**
   - Register a public OAuth app (no client secret) with loopback redirect `http://127.0.0.1:<port>/callback`.
   - Flow: generate `code_verifier` + S256 `code_challenge` -> open `https://huggingface.co/oauth/authorize` -> catch `code` on loopback server -> `POST https://huggingface.co/oauth/token` with `grant_type=authorization_code`, `client_id`, `code`, `redirect_uri`, `code_verifier`.
   - Save `access_token` in `Credentials::system()`.

## Python SDK snippets

```python
from huggingface_hub import HfApi, login, snapshot_download

# Verify token without writing to disk:
info = HfApi(token=token).whoami()

# Pull full model repo (uses HF_TOKEN env var or cached login):
local_dir = snapshot_download(
    repo_id="black-forest-labs/FLUX.1-schnell",
    ignore_patterns=["*.pt", "*.bin"],  # keep safetensors only when desired
    # token=token,  # optional if HF_TOKEN env var is set
)

# Persist token only if user explicitly opts in:
# login(token=token)
```

For single-file GGUF downloads:
```python
from huggingface_hub import hf_hub_download

gguf_path = hf_hub_download(
    repo_id="<org>/<model-GGUF>",
    filename="<model>.Q4_K_M.gguf",
)
```

## Notes & error handling

- `HF_HOME` overrides cache dir (default `~/.cache/huggingface`).
- Never commit tokens, `HF_HOME`, or downloaded weights to Git.
- Handle gated/private repos (`401`/`403` / `GatedRepoError`) by prompting the user to sign in and accept the model license on huggingface.co.
- Rust alternative (only if pulling GGUFs without Python later): `hf-hub` crate.
