---
description: "Default git commit message. Up to three sentences plus the shared attribution trailer. Every project uses this unless git/commit-format-iso26262.mdc or git/commit-format-do178c.mdc applies."
---

# Git Commit Message Format

## Requirement

Every git commit message SHALL use this format unless the project is aiming for certification

The text above the tilde line SHALL be at most three sentences, in plain engineering terms, stating what this atomic commit did. SHALL NOT use a bullet list, a changelog, or a second prose section.

When the project contains a `reqs/` directory, the line immediately above the tilde line SHALL be `Requirements:` followed by the requirement IDs this commit specifies, implements, or verifies. Separate IDs with commas. IDs only. SHALL NOT list a requirement this commit does not specify, implement, or verify. When `reqs/` exists and this commit completes none, that line SHALL be `Requirements: N/A`. When the project has no `reqs/` directory, omit the line.

```
Stop the task timer from firing before its delay elapses. The wake path compared ticks with a signed difference and wrapped early. The delay check now uses unsigned elapsed time.
Requirements: LLR-SCHED-004
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Prompt: {{verbatim prompt}}
Context: {{brief_description_of_what_this_code_does}}
Justification: {{justification_of_changes}}

Technical details:
- Model: {{specific_llm_model}}
- IDE: Cursor {{cursor_version}}
- Code style: {{language_specific_style_guide}}
- Dependencies: {{key_dependencies}}
- Tokens: {{estimated_tokens_used_for_changes}}
```

The `Requirements:` line in the example is present because that project has `reqs/`. Omit it when `reqs/` is absent.

## Filled fields

Every field SHALL be filled before the commit. A blank or inapplicable field SHALL be `N/A`. Use `UNKNOWN` or `UNASSESSED` when that is the correct value. SHALL NOT leave a `{{...}}` placeholder in the committed message.

- **Prompt:** the verbatim user prompt that produced the change
- **Context:** what this code does
- **Justification:** why the change was made
- **Model:** the model that made the change
- **IDE:** `Cursor` plus the Cursor version when known. The version SHALL be `N/A` when it is not known
- **Code style:** the language-specific style guide in use
- **Dependencies:** the key dependencies touched or required
- **Tokens:** an integer estimate of tokens used for the changes
