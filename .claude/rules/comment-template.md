---
description: "Source comment template for C, C++, Python, and Rust. Records why the code exists, and a Reference for a plan TODO or a markdown requirement line item."
paths:
  - "**/*.c"
  - "**/*.h"
  - "**/*.cc"
  - "**/*.hh"
  - "**/*.cpp"
  - "**/*.hpp"
  - "**/*.cxx"
  - "**/*.hxx"
  - "**/*.py"
  - "**/*.rs"
---

# Source Comment Template

## Requirement

Use this template when a comment is warranted in C, C++, Python, or Rust. A comment is warranted when the reason for the code is not obvious from the code itself.

This block SHALL also be written when the code completes a TODO checked off in a CURSOR plan, and when the code implements a requirement line item from a markdown file, even when the purpose of the code is obvious. A requirement line item is a list item that carries a requirement id. The comment SHALL precede the function or block that implements that TODO or requirement, in each source file where that implementation lives.

Outside those two cases, do not put this block on every function, and do not restate what the code already says.

The comment body is the plain text below, written in that language's comment syntax. Reproduce the lines that apply: same labels, same order, same `Label: value` spelling. Only the language's comment delimiters are added. Skip a field that does not apply. Do not fill a skipped field with `N/A`. `Reference` SHALL NOT be skipped in the two cases above.

## Comment block

```text
Purpose: {{why_this_exists}}
Rationale: {{why_this_approach}}
Assumptions: {{what_this_relies_on}}
Constraints: {{limits_that_shaped_this}}
Reference: {{plan_requirement_or_technical_document}}
```

`Reference` uses one label. Repeat that line when more than one reference applies.

- A checked-off plan TODO with no requirement id: `Reference: plans/20261210_205900_upload-retry.md`
- A requirement line item, including a TODO that carries a requirement id: `Reference: Req: REQ-014, plans/20261210_205900_upload-retry.md`. The path is the plan file for that Build. That single line cites the requirement id and the plan path.
- A technical document, when one applies: an additional line with a repository-relative path to a PDF or another stable technical document (standard, datasheet, or specification), plus a clause or section when one was used. Example: `Reference: docs/storage-api.pdf, clause 4.2`

The commit-message `Requirements:` line in `commit-template.md` applies when the project has a `reqs/` directory. This source `Reference` line cites the plan file.

## C

One `/* */` block SHALL immediately precede the function or the block it explains. Each field line SHALL use a ` * ` leader. `//` SHALL NOT be used for this record.

```c
/*
 * Purpose: Retry the upload once after a dropped connection.
 * Rationale: The storage API closes idle sockets, and a second attempt usually succeeds.
 * Assumptions: The upload is idempotent.
 * Constraints: Only one retry, and only on connection reset.
 * Reference: docs/storage-api.pdf, clause 4.2
 * Reference: Req: REQ-014, plans/20261210_205900_upload-retry.md
 */
void upload_with_retry(void)
{
    /* Implementation */
}
```

## C++

One `/* */` block SHALL immediately precede the declaration or block it explains, so the record stays one comment. Each field line SHALL use a ` * ` leader. `//` SHALL NOT be used for this record.

```cpp
/*
 * Purpose: Retry the upload once after a dropped connection.
 * Rationale: The storage API closes idle sockets, and a second attempt usually succeeds.
 * Assumptions: The upload is idempotent.
 * Constraints: Only one retry, and only on connection reset.
 * Reference: Req: REQ-014, plans/20261210_205900_upload-retry.md
 */
void Uploader::upload_with_retry()
{
    /* Implementation */
}
```

## Python

Python has no block comment, and a docstring is not this record. The record SHALL be consecutive `#` lines, one field per line, with no blank line inside the record, immediately above the function, class, or block it explains.

```python
# Purpose: Retry the upload once after a dropped connection.
# Rationale: The storage API closes idle sockets, and a second attempt usually succeeds.
# Assumptions: The upload is idempotent.
# Constraints: Only one retry, and only on connection reset.
# Reference: Req: REQ-014, plans/20261210_205900_upload-retry.md
def upload_with_retry() -> None:
    pass
```

## Rust

For items (`fn`, `struct`, `enum`, `const`, `static`, `mod`, `trait`, `impl`), the record SHALL be a contiguous `///` doc comment, one field per line, with no blank line before the item. `//!` SHALL be used only when the record documents the enclosing module. For a block that is not an item, one `/* */` block SHALL immediately precede it, because `///` would document the next item instead.

```rust
/// Purpose: Retry the upload once after a dropped connection.
/// Rationale: The storage API closes idle sockets, and a second attempt usually succeeds.
/// Assumptions: The upload is idempotent.
/// Constraints: Only one retry, and only on connection reset.
/// Reference: Req: REQ-014, plans/20261210_205900_upload-retry.md
fn upload_with_retry() {
    // Implementation
}
```

## Mandatory Rules

- Comments SHALL explain why the code exists, not simply restate what the code does. The TODO and requirement cases above still use this block when the purpose is obvious.
- Field labels and order SHALL match the comment block above.
- `Reference` SHALL be repeated once per reference. It SHALL NOT be skipped when the code completes a checked-off plan TODO or implements a requirement line item from a markdown file.
- Prompts, model names, and token counts SHALL stay in the commit message (`commit-template.md`), not in source comments.
