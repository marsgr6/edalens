# Contributing to EDALens

Bug reports, questions and pull requests are welcome.

## Report a problem or ask a question

Open an [issue](https://github.com/marsgr6/edalens/issues). For a bug, include:

- what you did, what you expected and what happened;
- `edalens.__version__`, your Python version, and how you ran it (app, notebook, browser
  mode, or the API);
- a small dataset or a few lines of code that show it. Do not attach private data.

## Set up

```bash
git clone https://github.com/marsgr6/edalens.git
cd edalens
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
python -m pip install -e ".[pdf,widgets]" pytest PyYAML packaging tomli ruff==0.13.2
python -m pytest
edalens                                              # run the app
```

Python 3.10 or newer works. The full checks that CI runs (lint, formatting, tests,
packaging) need Python 3.10 and the locked tools:

```bash
python -m pip install --require-hashes -r requirements-validation.lock
python scripts/validate.py
```

[docs/VALIDATION.md](docs/VALIDATION.md) explains each check.

## Make a change

1. Work on a branch and open a pull request against `main`.
2. For a bug, first add a test that fails because of it.
3. Put analysis code in `edalens/viz.py`, `stats.py`, `ts.py` or a Streamlit-free helper
   in `edalens/utils/`; pages in `edalens/views/` only collect options and show results.
   [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) describes the layers.
4. A new option also goes in `edalens/tools.py` (a test checks this) and must appear in
   the generated Python code.
5. Update `docs/FEATURES.md` or `docs/EXAMPLES.md`, and add a line to `CHANGELOG.md`.
6. If you used AI tools, say so in the pull request, and check the result yourself.

## Licence

EDALens is distributed under GPL-3.0-or-later. By contributing, you agree that your
contribution is released under the same licence.
