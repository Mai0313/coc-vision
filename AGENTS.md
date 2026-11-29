# Initializing a Project from This Template

This repository is a starting point, not an application to extend under the `lightning-hydra-template` identity. Treat the first substantial change as project initialization: establish the new project's identity, keep the pieces that serve it, and replace the bundled MNIST example with an intentional baseline before implementing product features.

The current scaffold is a PyTorch Lightning + Hydra Python package template managed with `uv`. First determine whether the requested project is:

- a PyTorch Lightning + Hydra training and evaluation project that uses this layout directly;
- a Python library, service, or CLI that benefits from this package layout and toolchain without the Lightning/Hydra training stack; or
- a project for which this template is unsuitable.

If Python remains appropriate, preserve the `src/` layout and adapt the existing toolchain. If another stack is chosen, make an explicit replacement plan for packaging, tests, formatting, dependency management, containerization, documentation, and CI before removing Python-specific files. Never leave a new repository half configured for two unrelated stacks.

## Initialization order

Complete the following phases in order. Do not add product features while template names, ownership, release targets, and executable examples still describe `lightning-hydra-template`.

1. Establish the project brief: intended users, target ML task or delivery form, supported platforms and accelerators, runtime requirements, CLI surface, persistence or external services, and release destination.
2. Choose the project identity and record the values below before bulk renaming.
3. Inventory every template placeholder and rename or replace each occurrence coherently.
4. Replace the MNIST example (`src/lightning_hydra_template/`, `configs/`, and `tests/`) with the smallest meaningful project baseline.
5. Adapt the existing checks, deployment paths, and documentation to that baseline.
6. Run the relevant local verification, then remove only scaffolding whose replacement is working and no longer needed.

Do not use a blind repository-wide replacement for display names, package identifiers, URLs, or container labels. These names have different syntax and consumers.

## Identity and placeholder inventory

Decide and keep a short mapping for these distinct values:

| Purpose           | Current template value                       | Where it matters                                                                                     |
| ----------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| GitHub repository | `Mai0313/lightning-hydra-template`           | README badge links, GitHub Pages, Actions, release links                                             |
| Distribution name | `lightning-hydra-template`                   | `[project].name`, build and publish artifacts                                                        |
| Import package    | `lightning_hydra_template`                   | `src/lightning_hydra_template/`, imports, `configs/` `_target_` paths, Hatch package settings, tests |
| Display name      | `Lightning Hydra Template`                   | README titles and `mkdocs.yml`                                                                       |
| Console commands  | `train`, `evaluate`, `predict`, and `export` | `[project.scripts]`, examples, Docker and Poe tasks                                                  |
| Owner and author  | `Mai0313`, `Wei`, `mai@mai0313.com`          | `CODEOWNERS`, package metadata, docs, image labels                                                   |
| Hosting URLs      | `mai0313.github.io/lightning-hydra-template` | package URLs, MkDocs, README links                                                                   |

Search the tracked repository, including hidden configuration and `configs/`, for `lightning-hydra-template`, `lightning_hydra_template`, `Lightning Hydra Template`, `Mai0313`, `mai0313.github.io`, `Wei`, and `mai@mai0313.com`. Inspect each match before editing it. Also search for the old repository URL after the first pass, because badges, release configuration, and documentation commonly use the full value rather than a short placeholder.

Choose a valid distribution name and a valid import name separately when needed. Hyphens work for a distribution name (`lightning-hydra-template`) but cannot be used in an import package (`lightning_hydra_template`). Rename `src/lightning_hydra_template/`, update all first-party imports, tests, and Hydra `_target_` paths under `configs/`, and update all related fields in `pyproject.toml` together:

- `[project]` metadata, `requires-python`, dependencies, optional dependencies (`cpu` / `cu132` / `onnx`), and URLs;
- `[project.scripts]` (`train`, `evaluate`, `predict`, `export`, or your chosen operator entry points). An operator tool with a `main()` and arguments lives inside the import package and gets an entry there, so it runs as `uv run --no-sync <command>`; an entry cannot reach `scripts/`, which the wheel does not package. An edit-and-run development script stays in `scripts/` and runs with `uv run --no-sync python -m scripts.<name>`;
- Hatch build include and wheel package paths;
- Poe tasks that invoke `train`, `evaluate`, `predict`, or `export`.

## Deliberate template settings

Preserve these intentional overrides during repository maintenance and template-sync sweeps unless the user explicitly asks to change them:

- **GitHub repository `is_template: true`**: this repository is a GitHub template, intentionally overriding `gh-repo-settings`'s default `is_template: false`.
- **Mutually exclusive `cpu` / `cu132` extras and pre-commit hooks**: `pyproject.toml` declares mutually exclusive `[project.optional-dependencies]` (`cpu` and `cu132`) with `[tool.uv] conflicts`, alongside an optional `onnx` extra for ONNX export and verification. Because of this:
    - `.pre-commit-config.yaml` intentionally omits `uv-sync`, so `post-checkout` / `post-merge` hooks do not silently overwrite a developer's `--extra cu132` environment with default PyPI wheels.
    - `.pre-commit-config.yaml` runs `ty` via a local `uv run --isolated --frozen --extra cpu --extra onnx --all-groups ty check` hook, working around `uv workspace metadata` failing on conflicting extras while keeping ONNX imports typed.
- **Package-only releases in `build_release.yml`**: `build_release.yml` builds and publishes Python sdist/wheel artifacts without PyInstaller binaries (PyTorch + CUDA binaries are not suitable for PyInstaller single-file bundles).

## Preserve documentation and repository signals

`README.md`, `README.zh-TW.md`, and `README.zh-CN.md` are part of the initial product surface. Keep every existing badge in every README permanently. Existing badges may only be modified to update URLs, repository identities, supported versions, package links, workflow names, or display data, and new badges may be added only when there is a real target for them. There is no later-project exception that permits deleting an existing badge. Keep the three language versions consistent in meaning.

Replace template-only prose such as the instruction to use this repository as a template. Retain and adapt useful sections for installation, configuration, examples, support boundaries, and security; local development and release use belong in `.github/CONTRIBUTING.md`. Do not claim a package registry release, GitHub Pages site, Docker image, supported platform, or service integration until it is actually configured.

`mkdocs.yml` and `scripts/gen_docs.py` form a documentation pipeline. Update site and repository metadata before enabling publication. The generated `docs/` directory is ignored and rebuilt by `make gen-docs`; edit source READMEs and code docstrings rather than treating generated output as the source of truth.

## Treat existing automation as a starting asset

Keep the existing GitHub Actions during initialization and modify them to the new project. Do not delete a workflow merely because its initial configuration is template-specific. After the project has reached a stable stage, remove a workflow only when evidence shows that its capability is no longer needed and the user explicitly confirms the reduction. Update affected documentation, badges, required checks, and related configuration in the same change, without deleting any existing README badge.

Review each existing workflow against the project brief:

| Workflow                                                            | Initial review question                                                                                                                                          |
| ------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `test.yml`                                                          | Do the Python versions, `--extra cpu --extra onnx` setup, coverage threshold, test paths, and Markdown-only trigger exclusion match supported runtimes and risk? |
| `code-quality-check.yml`                                            | Does the selected formatter, linter, type checker, and pre-commit suite fit the codebase?                                                                        |
| `code_scan.yml`                                                     | Which security scanners and CodeQL language configuration apply to the actual code?                                                                              |
| `deploy.yml`                                                        | Is GitHub Pages the chosen documentation host, and are its permissions and site settings enabled?                                                                |
| `build_image.yml`                                                   | Is there a production image, a valid Docker target, and an intended GHCR publishing policy?                                                                      |
| `build_release.yml`                                                 | Does Python package building and PyPI/GitHub Release publishing match the release policy?                                                                        |
| `release_drafter.yml`                                               | Does tag and draft-release behavior match the release policy?                                                                                                    |
| `auto_labeler.yml`, `semantic-pull-request.yml`                     | Do labels, branches, and Conventional Commit rules match the collaboration model?                                                                                |
| `auto_review_merge.yml`, `pre-commit-updater.yml`, `dependabot.yml` | Is unattended dependency approval, merge, or update acceptable for the new repository?                                                                           |

Adapt dependent configuration together: `.github/labeler.yml`, `.github/cliff.toml`, issue templates, `CODEOWNERS`, Dependabot ecosystems, and the CI descriptions in `.github/CONTRIBUTING.md`. The current labeler includes Python, TypeScript, and JavaScript globs; refine it only after the selected stack is known. Replace broad workflow permissions with the minimum permissions required by each retained workflow when the required publishing and automation behavior is clear.

Never put credentials in `.env.example`, source control, workflow files, or image labels. Define non-secret variable names and document where real secrets belong. Before enabling package publication, GHCR pushes, Pages deployment, release creation, or auto-merge, verify repository settings, token scopes, protected branches, and the required secrets outside the codebase.

## Python and ML baseline

This template uses `uv`, Hatchling, Ruff, ty, pytest, pre-commit, Zensical, PyTorch Lightning, and Hydra. Keep that integrated path intact until a deliberate alternative has been selected and tested. Sync with `uv sync --extra cpu --extra onnx --all-groups` (or `--extra cu132 --extra onnx --all-groups`) and pass `--no-sync` (or the matching `--extra`) to `uv run`; update `pyproject.toml` and regenerate `uv.lock` through `uv` when dependencies change.

The bundled MNIST `LightningDataModule`, `LightningModule`, Hydra configs, and tests prove training, evaluation, prediction, ONNX export, and Hydra composition end to end. When extending to a custom task (for example, object detection with a custom `Dataset` and variable-size target `collate_fn` in `data/components/`, pure `nn.Module` backbone/head in `models/components/`, `torchmetrics` mAP logging and `predict_step` in `models/`, and matching `configs/data/`, `configs/model/`, `configs/experiment/` YAML files), add it directly into the existing layout without restructuring.

Keep tests under `tests/` and prefer a structure that mirrors the source package. Preserve the coverage gate only when it reflects a meaningful test suite; adjust it intentionally rather than gaming it with exclusions or empty tests. Align `requires-python`, `.python-version`, the test matrix, Docker base image, and devcontainer image before declaring a supported Python version.

`Makefile` targets, pre-commit hooks, and docs commands are conveniences with cross-file dependencies. In particular, `make gen-docs` deletes and rebuilds `docs/`, and `make clean` deletes generated reports, caches, artifacts, and documentation before running Git maintenance. Inspect these commands before using them on local work that has not been committed.

## Containers and local services

`docker/Dockerfile`, `.devcontainer/`, `docker-compose.yaml`, and `.env.example` are optional capabilities, not evidence that every new project needs Redis, PostgreSQL, MongoDB, MySQL, an application image, or the listed editor extensions.

Decide which runtime services the project needs, then revise the Compose services, health checks, ports, volumes, environment variables, image labels, and application command as one change. Keep loopback-only ports and non-root container execution unless the requirements justify a different exposure model. Update the Docker base runtime and devcontainer extensions to match the selected stack. Do not publish an image until its entrypoint, build target, registry policy, and runtime configuration have been verified.

## Verification and staged cleanup

After the identity and minimal baseline are in place, verify the paths that the new project keeps:

```bash
uv sync --extra cpu --extra onnx --all-groups
uvx pre-commit run -a
uv run --no-sync pytest
uv run --no-sync train trainer=cpu +trainer.fast_dev_run=true
uv build
```

Run `make gen-docs` and `uv run --no-sync zensical build` when retaining documentation, and build or exercise containers when retaining Docker support. Verify workflow YAML and inspect Actions configuration before relying on deployment or publication.

Before considering initialization complete, inspect `git diff` and search again for template identifiers. Ensure that references left behind are either intentional provenance or have been renamed. Confirm that the README badges still exist and point to the new project where applicable.

Only after the new baseline works should you remove unused example code, unsupported service definitions, package scripts, devcontainer extensions, dependency groups, or documentation sections. Each deletion must have a reason, a replacement or explicit decision, and verification that no remaining configuration calls it. Workflow reductions follow the stricter confirmation rule above, and existing README badges remain permanent. Prefer a small, working initial surface over preserving a broad but misleading template feature set.

## Ongoing work after initialization

For feature work, keep changes scoped, add tests for behavior changes and regressions, update public documentation with the implementation, and run the applicable formatter, linter, type checks, and tests before proposing a change. Use short English Conventional Commit messages when commits are requested. Keep pull requests as drafts until the chosen checks pass, then ask before marking them ready for review.
