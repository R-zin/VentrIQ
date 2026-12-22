# Contributing & quality gates

## Repository layout

```text
VentrIQ/
├── configs/        # YAML settings for Phases 2, 4, 5
├── docs/           # this documentation site (MkDocs + Material)
├── notebooks/      # step-by-step Jupyter walkthroughs for Phases 1-5
├── reports/        # generated reports & figures (committed for review)
├── scripts/        # command-line entry points, one per task
├── src/
│   ├── data/           # Phases 1 & 3: loading, manifest, PyTorch dataset, splits
│   ├── preprocessing/  # Phases 2 & 5: signal QC, rectification, image enhancement
│   ├── rendering/      # Phases 4 & 5: ECG paper renderer, phone-photo simulator
│   ├── vision/         # Phase 6: image conversion, MobileNetV3 training & inference
│   └── utils/          # paths & logging
├── tests/          # pytest suite (unit, stress, end-to-end)
├── mkdocs.yml      # docs site configuration
└── pyproject.toml  # dependencies (uv)
```

## Quality gates

CI runs these on every push and pull request. Run them locally before opening a PR:

=== "Tests"

    ```bash
    uv run pytest --cov=src --cov-report=term-missing --cov-fail-under=85
    ```

=== "Lint & format"

    ```bash
    uv run ruff check src scripts tests
    uv run ruff format --check src scripts tests
    ```

=== "Types"

    ```bash
    uv run mypy src
    ```

=== "Docs"

    ```bash
    uv sync --group docs
    uv run mkdocs build --strict
    ```

CI also runs every pipeline script end to end on mock data
(`.github/workflows/ci.yml`, job *Clinical Pipeline Integration*).

## Writing documentation

- Pages are Markdown files in `docs/`. Add new pages to `nav` in `mkdocs.yml`.
- Preview with live reload: `uv run mkdocs serve`.
- **API pages are automatic.** Write Google-style docstrings (`Args:`, `Returns:`) and they appear in the
  [Python API](../reference/api/index.md) reference.
- **CLI pages are automatic.** Add `<!-- cli-help: scripts/your_script.py -->` to a page to embed that
  script's `--help` output.
- **Figures:** anything in `reports/figures/` is available at `assets/figures/<name>.png`.
- **Glossary tooltips:** add `*[ABBR]: explanation` to `docs/includes/abbreviations.md` and
  every occurrence on the site gets a hover tooltip.
- Useful Material features: admonitions (`!!! tip`), collapsible blocks (`??? info`),
  content tabs (`=== "Tab"`), Mermaid diagrams and code annotations (`# (1)!`). See the
  [Material reference](https://squidfunk.github.io/mkdocs-material/reference/).

## Publishing the docs

The *Docs* workflow (`.github/workflows/docs.yml`) builds the site with `--strict` on every
pull request. On pushes to `main` it deploys the site to GitHub Pages. One-time setup by a
repository admin: **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Ground rules

- Never commit patient data, `.npy` files or model checkpoints (they are git-ignored).
- Keep the official EchoNext splits; never estimate anything on validation or test data.
- Every new feature comes with tests, and docs if it is user-facing.
