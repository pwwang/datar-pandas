# Property tests

These property tests encode general invariants derived from historical datar-pandas bug fixes.
They cover core pandas-backend behavior, dplyr verbs, and the tidyr pivot_wider list-column contract.
Mapping details are in mapping.json and MAPPING.md; new bugs found are documented in NEW_BUGS.md.

Run from the worktree root:

`/home/pwwang/github/datar-pandas/.venv/bin/python -m pytest tests/property -p no:cacheprovider -o addopts="" -q`

Hypothesis uses deterministic settings: `deadline=None` and `database=None`.
Core tests use `max_examples=40`, dplyr tests `max_examples=50`, and tidyr tests `max_examples=25`.
No tests use network, sleeps, or external writes, and they are order-independent.
