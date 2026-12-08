# AGENTS.md

Talk to me ELI5 by default and go deeper if I ask.
Run offline tests in the `rragent` env with `RRA_OFFLINE_TESTS=1` and `CNKI_ENABLED=false`.
Never fabricate papers, metadata, DOIs, results, or citations; never weaken evidence/citation/gate validation for speed or simplicity.
Never bypass login, CAPTCHA, paywalls, or rate limits.
Do not add AI co-author attribution to Git commits or PRs.
Code lives under `app/`, tests under `tests/` (enforced by `tests/test_architecture_boundaries.py` and `tests/test_doc_invariants_guard.py`).
