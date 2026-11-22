# CABT engine setup

Follow the [PokéCoach quickstart](../../README.md#run-it) from this checkout. The one-time setup command builds a local `cg` package from two sources.

- PokéCoach supplies [its Python API](../../deepmew_ex/coach/cabt/api.py). It reads the native card catalog, converts observations into Python objects and calls native search. Field names and numeric identifiers follow the [published CABT interface](https://matsuoinstitute.github.io/cabt/api.html).
- Kaggle supplies the native library, `game.py`, `sim.py` and the package initializer. Setup downloads these four files over HTTPS, verifies their pinned SHA-256 hashes and caches them under `outputs/cabt-sdk/`. [Pinned GitHub runtime](https://github.com/Kaggle/kaggle-environments/tree/03ab2cc235b719e5a3bd0d19e2d2c62c65a4c303/kaggle_environments/envs/cabt/cg)

The setup supports Windows x64, Linux x86-64 or ARM64, and Apple Silicon Python. The server and its isolated AI worker use the same installed package. Network access for the engine is needed during setup only.

For an existing compatible manual installation, the server can also resolve a complete `cg` package here or on `PYTHONPATH` when the managed runtime is absent.
