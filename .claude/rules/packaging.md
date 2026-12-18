---
description: "Debian package artifact naming with Git provenance. Always loaded; enforced only when a project builds, publishes, or releases .deb packages."
---

# Debian Package Filename

## Requirement

This rule is always loaded. It SHALL be enforced only when a project builds, publishes, or releases `.deb` packages, including local builds, CI, and release pipelines.

A project with no Debian packaging SHALL NOT add Debian packaging to satisfy this rule.

When a project produces `.deb` artifacts, every existing and future `.deb` target SHALL emit the filename below. The Git provenance suffix is mandatory.

`<name>` is the existing unversioned artifact stem. `powerpc-vle-llvm.deb` is that stem only. Generated artifacts SHALL NOT keep the bare name.

## Filename

```
<name>[-<tag>]~git<YYYYMMDD>.<commit>[.dirty].deb
```

The tag is copied as Git records it, including a leading `v`.

| Git state | Generated filename |
| --- | --- |
| Untagged, clean | `powerpc-vle-llvm~git20261208.fa4c65502927.deb` |
| Untagged, dirty | `powerpc-vle-llvm~git20261208.fa4c65502927.dirty.deb` |
| Tagged, clean | `powerpc-vle-llvm-v1.0.0~git20261208.fa4c65502927.deb` |
| Tagged, dirty | `powerpc-vle-llvm-v1.0.0~git20261208.fa4c65502927.dirty.deb` |

## Enforcement

- **Tag.** Include `-<tag>` only when that exact commit is tagged. SHALL NOT use `git describe` or any ancestor tag. If several tags point at that commit, the build SHALL fail until one tag is selected explicitly.
- **Date.** `<YYYYMMDD>` SHALL be the committer date in UTC. SHALL NOT use the author date or the build clock.
- **Commit.** `<commit>` SHALL be exactly 12 lowercase hexadecimal digits, the leading digits of the object id. This applies to both SHA-1 and SHA-256 repositories.
- **Dirty.** Append `.dirty` when the worktree has staged, unstaged, untracked, or submodule changes.
- **Missing Git metadata.** The packaging target SHALL fail. SHALL NOT invent a date, commit, tag, or `0` revision.
- **Debian metadata.** The filename does not replace control data. `Package`, `Version`, and `Architecture` inside the `.deb` SHALL stay valid Debian fields.

## Verification

A project that builds `.deb` files SHALL have automated tests covering:

- The four filename rows above: untagged clean, untagged dirty, tagged clean, and tagged dirty.
- Rejection of an ancestor tag.
- Failure when several tags point at the exact commit and none has been selected.
- Failure when Git metadata is missing.
