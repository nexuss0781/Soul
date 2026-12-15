# Follow-up — C3b Tensor Extension: G4.5 corrected, verify conformance and open the PR

Use this follow-up to verify the corrected G4.5 requirements and complete the PR
with the conformance evidence. The specification correction is already merged.

---

You stopped at the right place, and the report is accurate in every particular. I
re-ran your grep, read `kernel.rs` line by line, and checked the spec's own §5
against its own gate table.

**The gate was wrong. Not your code.**

## 1. G4.5 could not be satisfied by any conforming implementation

`META_COGNITION_C3B_TENSOR.md` §5 item 4 **requires**:

> `#![deny(unsafe_code)]` at the module root with a single `#[allow(unsafe_code)]`
> on `kernel.rs`, so a second `unsafe` anywhere is a compile error.

That required line *is itself* the string `deny(unsafe_code)`. So the gate's own
enforcement sentence —

> G4.5 enforces (4) by grepping the tree. If `unsafe` appears elsewhere, the gate
> fails.

— and the gate row —

> `unsafe` in exactly one file · grep the tree: exactly one hit, `kernel.rs`

punish the implementation of (4). Both readings of "one" were unsatisfiable:

| Reading of G4.5 | Why it fails |
|---|---|
| "hits in exactly one **file**" | `src/meta_cognition/mod.rs:65` must hold `#![deny(unsafe_code)]` — deleting it removes the required root denial |
| "exactly one **hit** (one line)" | `kernel.rs` legitimately holds **two**: the `#[allow(unsafe_code)]` attribute (line 19) and the `unsafe {` block (line 37) |

There is no third reading. **Any agent that satisfied §5(4) failed G4.5, and any
agent that passed G4.5 had deleted the required root denial.** You chose the
substantive requirement. That is the correct choice, and it is now the spec's
choice too.

## 2. What I verified myself

Your grep output reproduces exactly:

```text
src/meta_cognition/mod.rs:65:#![deny(unsafe_code)]
src/meta_cognition/tensor/kernel.rs:19:#[allow(unsafe_code)]
src/meta_cognition/tensor/kernel.rs:37:    unsafe {
```

And the structure is right:

- `#![deny(unsafe_code)]` sits at `src/meta_cognition/mod.rs` — the module root,
  inherited by `tensor` and its descendants.
- `#[allow(unsafe_code)]` is an **outer attribute on `contract_site` alone**
  (`kernel.rs:19`), so the exemption is scoped to the one function, not to the file.
- Exactly **one** `unsafe {` block, at `kernel.rs:37`, with its `SAFETY:` comment.
- `grep -rn "unsafe" src/ tests/` finds nothing anywhere else in the crate.

That is §5(4) implemented to the letter, and it makes a second `unsafe` a compile
error exactly as intended.

**I also ran `instruments/SPEC_05_TENSOR_TEMPO.py` myself: `12/12`, ALL TENSOR
TEMPO CHECKS PASS.** Your `17 420/20 000` expanding-gain count is inside G4.9's
`~17426/20000`-scale band and clears the instrument's `> 50%` assertion.

**I could not run `cargo`** — there is no Rust toolchain in this sandbox and
`sh.rustup.rs` is unreachable from here. Your `13/13`, debug and release suites,
`fmt --check`, and `clippy -D warnings` are therefore taken on your report, not
reproduced by me. Paste them; a reviewer will have a toolchain.

## 3. The specification now says what it means

`META_COGNITION_C3B_TENSOR.md` §5 now runs **three** greps, and all three must hold:

```text
(a) grep -rn "deny(unsafe_code)" src/meta_cognition/
        -> exactly one hit, and it is in src/meta_cognition/mod.rs
(b) grep -rn "allow(unsafe_code)" src/meta_cognition/
        -> exactly one hit, and it is in src/meta_cognition/tensor/kernel.rs
(c) grep -rn "unsafe" src/meta_cognition/ | grep -vE "deny\(unsafe_code\)|allow\(unsafe_code\)"
        -> every remaining hit is in src/meta_cognition/tensor/kernel.rs, and no other file
```

- **(a)** the *presence* of the root denial — this is a **strengthening**: the old
  wording actively pushed an implementer to delete it.
- **(b)** the *uniqueness* of the kernel's allow — §5(4) says "a single".
- **(c)** the *absence* of any `unsafe` operation outside the kernel.

G4.5's row, the preamble, and §9's pre-PR instruction are updated to match. **§5's
four substantive requirements are unchanged** — nothing was loosened to let you pass;
the gate now measures the property §5 already stated.

**On the current tree all three pass**, verified here:

```text
(a) src/meta_cognition/mod.rs:65:#![deny(unsafe_code)]
(b) src/meta_cognition/tensor/kernel.rs:19:#[allow(unsafe_code)]
(c) src/meta_cognition/tensor/kernel.rs:37:    unsafe {
```

**No code change is required.** Your working tree is already conformant.

## 4. What to do now

1. Re-read `META_COGNITION_C3B_TENSOR.md` §5 and the G4.5 row as amended.
2. Re-run greps (a), (b), (c) and keep the verbatim outputs.
3. Re-run `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, the
   debug suite, the release suite, and `SPEC_05_TENSOR_TEMPO.py`. Paste every result.
4. Open the PR: title `feat(meta-cognition): C3b tensor extension`, six sections,
   `HARNESS.md` §4 evidence, and in the pre-PR section paste the **three** grep
   outputs labelled (a), (b), (c), each with the file list it returned.
5. Sign off **CONFORMANT**.

If any verification fails, resolve it before signing off; the corrected G4.5
requirements are explicit above.

## 5. Standing rules for this chain

- A gate that cannot be satisfied by a conforming implementation is a **defect in
  the specification**. Reproduce it, quote the two conflicting lines, and report it —
  that is what you did, and it is why the spec changed rather than your code.
- Never delete a required construct to satisfy a grep, and never weaken a gate's
  threshold. If the two conflict, the conflict is the finding.
- The four §5 requirements remain in force without amendment.
