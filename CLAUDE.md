# CLAUDE.md

This file provides guidance to AI assistants (Claude and others) working in this repository.

## Repository Status

This is a newly initialized repository. It has no committed source files yet. This CLAUDE.md serves as the foundational document for establishing conventions as the project grows.

## Git Workflow

### Branch Naming
- Feature branches: `feature/<short-description>`
- Bug fixes: `fix/<short-description>`
- Documentation: `docs/<short-description>`
- AI-assisted work: `claude/<task-description>-<session-id>`

### Commit Messages
- Use the imperative mood: "Add feature" not "Added feature"
- Keep the subject line under 72 characters
- Reference issue numbers where applicable: `Fix login bug (#42)`
- Separate subject from body with a blank line when more detail is needed

### Push Protocol
- Always push with tracking: `git push -u origin <branch-name>`
- Never force-push to `main` or `master`
- Open a pull request for review before merging into the default branch

## Development Conventions

### Code Style
- Prefer readability over cleverness
- Keep functions small and single-purpose
- Avoid adding comments that simply restate what the code does; comment *why* when logic is non-obvious
- Delete dead code rather than commenting it out

### Error Handling
- Validate at system boundaries (user input, external APIs, file I/O)
- Do not add defensive checks for conditions that cannot occur
- Prefer explicit error messages that help diagnose the root cause

### Testing
- Write tests alongside new functionality, not as an afterthought
- Test behavior, not implementation details
- Keep tests independent and idempotent (no shared mutable state between tests)

### Dependencies
- Add only dependencies that are actively needed
- Prefer well-maintained libraries with clear licenses
- Pin versions in lock files; keep them up to date

## Working with AI Assistants

### Before Making Changes
- Read any relevant source files before proposing modifications
- Understand existing patterns before introducing new ones
- Check for existing utilities before creating new ones

### Scope of Changes
- Make only changes that are directly requested or clearly necessary
- Do not refactor surrounding code unless asked
- Do not add docstrings, comments, or type annotations to unchanged code
- Do not introduce feature flags or backwards-compatibility shims when the code can simply be changed

### Security
- Never commit secrets, credentials, or API keys
- Validate and sanitize all external input
- Avoid introducing command injection, XSS, SQL injection, or other OWASP Top 10 vulnerabilities

## Project Structure (To Be Established)

As the project is populated, update this section with:

```
<project-root>/
├── CLAUDE.md          # This file
├── README.md          # Human-facing project overview
├── src/               # Source code
├── tests/             # Test suite
├── docs/              # Extended documentation
└── <config files>     # e.g., package.json, pyproject.toml, Makefile
```

## Commands (To Be Established)

Once the project is set up, document the key commands here. Common examples:

| Purpose       | Command             |
|---------------|---------------------|
| Install deps  | `<install command>` |
| Run tests     | `<test command>`    |
| Lint / format | `<lint command>`    |
| Build         | `<build command>`   |
| Run locally   | `<run command>`     |

Update this table with real commands as soon as the project tooling is chosen.
