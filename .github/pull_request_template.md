## Summary

<!-- What does this change and why? Link the related issue, for example "Closes #12". -->

## Checklist

- [ ] If behavior changed, `spec/spec-v1.md` is updated first and describes the new behavior.
- [ ] If behavior changed, both engines (`src/rust` and `src/cpp`) implement it, and the fixtures are regenerated with `inst/conformance/make-fixtures.R` where affected.
- [ ] No code is shared or copied between `src/rust` and `src/cpp`.
- [ ] Tests cover the change in each affected layer (Rust, C++, R).
- [ ] All checks in `CONTRIBUTING.md` pass locally.
