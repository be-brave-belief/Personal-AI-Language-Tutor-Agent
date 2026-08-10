# Changelog

## 2026-08-10

- Added the deterministic quiz quality gate and local quality review records.
- Added long-term concrete error events for writing, image homework and wrong-question review.
- Added `/learning-errors` reporting and repeated-error reinforcement suggestions.
- Moved all phase documents into `docs/phases/`.
- Added architecture, operations, project-status and verification documentation.
- Added `scripts/verify.ps1` for repeatable Ruff, pytest and compile checks.
- Added generated-cache and build-artifact ignores to `.gitignore`.

## Maintenance rule

Every feature implementation should update these files in the same change:

1. the relevant service/model/repository code
2. at least one focused test
3. the relevant phase document
4. `docs/PROJECT_STATUS.md` and this changelog when the public feature set changes
