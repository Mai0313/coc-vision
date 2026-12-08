# AGENTS.md

CoC Vision trains Clash of Clans ML models (unit/building detectors, field segmentation, and future attack or policy models) with PyTorch Lightning + Hydra and exports them to ONNX for `Mai0313/ai_coc`, which loads them with onnxruntime. The repository started from `Mai0313/lightning-hydra-template`; the MNIST example stays as the template's own end-to-end check, so keep every template capability (loggers, trainers, the Optuna search, predict and ONNX export) working.

Read `.agents/skills/experiments/SKILL.md` before adding or changing anything under `configs/` or planning, running or recording a new detector generation or ablation. Keep `.claude/skills` as a symlink to `.agents/skills` (do not replace it with a regular file; on Windows set `git config core.symlinks true`). Once a new model generation is merged and the user confirms it is ready for deployment, file a handoff issue in `Mai0313/ai_coc` with the archived export paths, ONNX I/O contract and sidecar schema, verified accuracy/latency, and scope boundaries so a downstream agent can integrate it cold.

## Game data stays out of git

The unit icons, real battle cards and battle frames are the game's own art and screens. They live in `data/coc/` (git-ignored), the path Hydra's `paths.coc_data_dir` points at, which `configs/local/` can override per machine. Never commit them, any picture rendered from them (synthetic samples, review sheets), trained checkpoints or exported ONNX models. This repository reads nothing outside `data/coc/`: no path into the game tool's checkout or settings, only the folders and manifests the README's Data Format section describes. Tests build their own fake icons and cards in a temporary directory and never read the real data folder.

## Deliberate template settings

Preserve these intentional overrides during repository maintenance and template-sync sweeps unless the user explicitly asks to change them:

- **Mutually exclusive `cpu` / `cu132` extras and pre-commit hooks**: `pyproject.toml` declares mutually exclusive `[project.optional-dependencies]` (`cpu` and `cu132`) with `[tool.uv] conflicts`, alongside an optional `onnx` extra for ONNX export and verification. Because of this:
    - `.pre-commit-config.yaml` intentionally omits `uv-sync`, so `post-checkout` / `post-merge` hooks do not silently overwrite a developer's `--extra cu132` environment with default PyPI wheels.
    - `.pre-commit-config.yaml` runs `ty` via a local `uv run --isolated --frozen --extra cpu --extra onnx --all-groups ty check` hook, working around `uv workspace metadata` failing on conflicting extras while keeping ONNX imports typed.
- **Package-only releases in `build_release.yml`**: `build_release.yml` builds and publishes Python sdist/wheel artifacts without PyInstaller binaries (PyTorch + CUDA binaries are not suitable for PyInstaller single-file bundles).

## Preserve documentation and repository signals

`README.md`, `README.zh-TW.md`, and `README.zh-CN.md` are part of the initial product surface. Keep every existing badge in every README permanently. Existing badges may only be modified to update URLs, repository identities, supported versions, package links, workflow names, or display data, and new badges may be added only when there is a real target for them. There is no later-project exception that permits deleting an existing badge. Keep the three language versions consistent in meaning.

Retain and adapt useful sections for installation, configuration, examples, support boundaries, and security; local development and release use belong in `.github/CONTRIBUTING.md`. Do not claim a package registry release, GitHub Pages site, Docker image, supported platform, or service integration until it is actually configured.

`mkdocs.yml` and `scripts/gen_docs.py` form a documentation pipeline. Update site and repository metadata before enabling publication. The generated `docs/` directory is ignored and rebuilt by `make gen-docs`; edit source READMEs and code docstrings rather than treating generated output as the source of truth.

## Treat existing automation as a starting asset

The workflows and `.github/labeler.yml`, `.github/cliff.toml`, `CODEOWNERS` and Dependabot still hold the template's defaults; review each against what this project actually builds and publishes before relying on it.

Remove a workflow only when evidence shows that its capability is no longer needed and the user explicitly confirms the reduction. Update affected documentation, badges, required checks, and related configuration in the same change, without deleting any existing README badge.

Never put credentials in `.env.example`, source control, workflow files, or image labels. Define non-secret variable names and document where real secrets belong. Before enabling package publication, GHCR pushes, Pages deployment, release creation, or auto-merge, verify repository settings, token scopes, protected branches, and the required secrets outside the codebase.

## Python and ML baseline

This template uses `uv`, Hatchling, Ruff, ty, pytest, pre-commit, Zensical, PyTorch Lightning, and Hydra. Keep that integrated path intact until a deliberate alternative has been selected and tested. Sync with `uv sync --extra cpu --extra onnx --all-groups` (or `--extra cu132 --extra onnx --all-groups`) and pass `--no-sync` (or the matching `--extra`) to `uv run`; update `pyproject.toml` and regenerate `uv.lock` through `uv` when dependencies change.

When extending to a custom task (for example, object detection with a custom `Dataset` and variable-size target `collate_fn` in `data/components/`, pure `nn.Module` backbone/head in `models/components/`, `torchmetrics` mAP logging and `predict_step` in `models/`, and matching `configs/data/`, `configs/model/`, `configs/experiment/` YAML files), add it directly into the existing layout without restructuring.

An operator tool with a `main()` and arguments lives inside the import package and gets an entry in `[project.scripts]`, so it runs as `uv run --no-sync <command>`; an entry cannot reach `scripts/`, which the wheel does not package. An edit-and-run development script stays in `scripts/` and runs with `uv run --no-sync python -m scripts.<name>`.

Keep tests under `tests/` and prefer a structure that mirrors the source package. Preserve the coverage gate only when it reflects a meaningful test suite; adjust it intentionally rather than gaming it with exclusions or empty tests. Align `requires-python`, `.python-version`, the test matrix, Docker base image, and devcontainer image before declaring a supported Python version.

`Makefile` targets, pre-commit hooks, and docs commands are conveniences with cross-file dependencies. In particular, `make gen-docs` deletes and rebuilds `docs/`, and `make clean` deletes generated reports, caches, artifacts, and documentation before running Git maintenance. Inspect these commands before using them on local work that has not been committed.

## Containers and local services

`docker/Dockerfile`, `.devcontainer/`, `docker-compose.yaml`, and `.env.example` are optional capabilities, not evidence that every new project needs Redis, PostgreSQL, MongoDB, MySQL, an application image, or the listed editor extensions.

Decide which runtime services the project needs, then revise the Compose services, health checks, ports, volumes, environment variables, image labels, and application command as one change. Keep loopback-only ports and non-root container execution unless the requirements justify a different exposure model. Update the Docker base runtime and devcontainer extensions to match the selected stack. Do not publish an image until its entrypoint, build target, registry policy, and runtime configuration have been verified.

## Verification

```bash
uv sync --extra cpu --extra onnx --all-groups
uvx pre-commit run -a
uv run --no-sync pytest
uv run --no-sync train trainer=cpu +trainer.fast_dev_run=true
uv build
```

Run `make gen-docs` and `uv run --no-sync zensical build` when retaining documentation, and build or exercise containers when retaining Docker support. Verify workflow YAML and inspect Actions configuration before relying on deployment or publication.

## Ongoing work

For feature work, keep changes scoped, add tests for behavior changes and regressions, update public documentation with the implementation, and run the applicable formatter, linter, type checks, and tests before proposing a change. Use short English Conventional Commit messages when commits are requested. Keep pull requests as drafts until the chosen checks pass; merging on green needs no further approval.
