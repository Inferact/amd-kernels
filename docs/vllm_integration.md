# Integrating amd-kernels into vLLM

This page explains how commits on `main` are versioned and how to update the `amd-kernels` pin in upstream
[`vllm-project/vllm`](https://github.com/vllm-project/vllm).

## Automatic tags on every `main` commit

Every commit that lands on `Inferact/amd-kernels`'s `main` branch (every merged PR) is tagged automatically by
[`.github/workflows/tag-main.yml`](../.github/workflows/tag-main.yml) with:

```text
v<YYYYMMDD>.<NN>+<sha7>
```

- `<YYYYMMDD>`: commit date in UTC.
- `<NN>`: 0-indexed position among that UTC day's commits on `main`'s first-parent line (`00` for the first merge of
  the day), computed from git history rather than counting existing tags.
- `<sha7>`: 7-character commit hash as the PEP 440 local version label.

`pyproject.toml` uses `setuptools-scm`, so `pip` reads the tag directly as a PEP 440 version
(`<YYYYMMDD>.<N>+<sha7>`). On pull requests the workflow runs in dry-run mode; the tag is pushed immediately after
merge. To look up the latest tag:

```bash
git ls-remote --tags --sort=-v:refname https://github.com/Inferact/amd-kernels.git 'v*' | head -n 5
```

## Bumping the pin in `vllm-project/vllm`

Upstream vLLM pins `amd-kernels` in one place, [`docker/Dockerfile.rocm`](https://github.com/vllm-project/vllm/blob/main/docker/Dockerfile.rocm):

```dockerfile
ARG AMD_KERNELS_REPO="https://github.com/Inferact/amd-kernels.git"
ARG AMD_KERNELS_TAG="v<YYYYMMDD>.<NN>+<sha7>"
```

That build stage is copied into both the serving (`vllm-openai`) image and the ROCm CI test image.

### Steps

1. **Pick the target tag** from `Inferact/amd-kernels`'s `main` tags and update `ARG AMD_KERNELS_TAG` in
   `docker/Dockerfile.rocm`. Run `git grep` on the old tag / hash to confirm no other file pins it.
2. **Verify the tag installs cleanly** with the exact Dockerfile install command (CPU-only, no GPU needed):

   ```bash
   pip install --no-cache-dir --no-deps --target /tmp/akr-check \
       "amd-kernels @ git+https://github.com/Inferact/amd-kernels.git@<NEW_TAG>"
   ```

3. **Verify symbol compatibility against vLLM `main` (and any dependent PR branch)**:
   scan `vllm/` and `tests/` for all `amd_kernels` imports, attribute lookups, and dynamic entry tables, and import
   each against `/tmp/akr-check` (stubbing GPU-only deps such as `flydsl` / `aiter` / `torch` on CPU, with a negative
   control for a non-existent symbol). Confirm every existing reference on vLLM `main` still resolves with `0` missing
   symbols, and any new symbols needed by follow-up vLLM route PRs resolve at `<NEW_TAG>`.
4. **Run pre-commit** on the modified Dockerfile:

   ```bash
   pre-commit run --files docker/Dockerfile.rocm
   ```

5. **Open the PR on `vllm-project/vllm`**:
   - Title: `[ROCm][Docker] Bump AMD_KERNELS_TAG to <NEW_TAG>`
   - Body: include the Motivation, the 1-line Modification, the CPU install + symbol-resolution verification table, the
     list of `Inferact/amd-kernels` PRs in `<OLD_SHA>..<NEW_SHA>`, and links to any vLLM route PRs unblocked by the
     bump.
   - Reference examples:
     - [`vllm-project/vllm#74721`](https://github.com/vllm-project/vllm/pull/74721) (full verification template,
       including the old-vs-new symbol resolution table against `main` and a downstream route PR).
     - [`vllm-project/vllm#74481`](https://github.com/vllm-project/vllm/pull/74481) (standalone 1-line bump PR).

### Standalone bump vs. folded into a route PR

- Open a **standalone 1-line bump PR** when multiple vLLM PRs depend on the newly merged kernels or when existing
  routes benefit immediately from optimizations in the new tag.
- If only a single vLLM route PR needs the new tag, it can carry the `docker/Dockerfile.rocm` bump directly (for
  example, `#74721` was folded into the route PR it unblocked).

For the op-entry contract that vLLM routes call (`amd_kernels.<category>`, `*_blocker`, `prepare_*`), see
[`docs/op_entries.md`](op_entries.md).
