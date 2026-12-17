# astilbe development rules

- Keep package code, tests and scripts separate. Development tools belong to the `dev` dependency group.
- State what a recipe is taken from. Separate what a paper or model card says from this project's own choices, and do not describe a reimplementation as a reproduction.
- Fix the rule of a comparison before its results are seen, and do not change it afterwards.
- Write public documentation in English. It must be sufficient without personal notes, private files or machine-specific paths. Outputs must not record local directory layouts.
- Use `mise run setup` after an intentional dependency change; use `mise run check` for validation. Checks must not resolve or update dependencies, and must not download models or datasets.
- Add behaviour-based regression tests for fixes. Do not suppress checks globally to hide failures.
- Keep source-only edits, commit creation, history rewriting, push, tags and publication as distinct authorizations.
- Report actual commands and results. CI configuration is not evidence that hosted CI ran.
- Use one argument per line in multiline calls; keep simple short calls compact.
