# TOOLCHAIN.md — Rust install & verification guide (pinned 1.99.0 toolchain)

**Purpose.** Every WP harness prompt (§10) requires gate evidence from a **pinned temporary
toolchain** installed under `/tmp/rust-toolchain`. This file is the single source of truth for
**how to install it and how to verify it**, including what to do in restricted sandboxes where
the standard installer cannot reach its download hosts. Agents must follow §5's attempt order —
a refusal (BLOCKED report) is only legitimate after every applicable method has been tried and
its output recorded.

## 0. The pin (non-negotiable)

| Component | Required version | Ships with |
|---|---|---|
| `rustc` | **1.99.0** | toolchain 1.99.0 |
| `cargo` | **1.99.0** | toolchain 1.99.0 |
| `rustfmt` | **1.10.0** | rustfmt component of toolchain 1.99.0 |
| Clippy (`cargo clippy`) | **0.1.99** | clippy component of toolchain 1.99.0 |

Component versions are **not chosen independently**: rustfmt 1.10.0 and Clippy 0.1.99 are the
component builds bundled with Rust 1.99.0. Installing toolchain `1.99.0` with components
`rustfmt,clippy` yields exactly the pin. If a version check (§4) differs, STOP — do not
substitute a system/default toolchain.

Context: the vision crate MSRV is **1.89** (`rust-version` in both manifests) and the existing
repo CI `verify` job uses 1.99.1; the 1.99.0 local pin exists so local evidence matches CI-era
tooling. A different-but-newer toolchain is still a pin violation for gate evidence.

## 1. What a "complete" toolchain consists of

A rustup toolchain (e.g. `1.99.0-x86_64-unknown-linux-gnu`) contains:

- `rustc` — the compiler
- `cargo` — package manager / build driver (+ `cargo-clippy` proxy when clippy is installed)
- `rust-std-<host-triple>` — standard library for the host target (**required**)
- `rustfmt` — formatter (component `rustfmt`, **required**)
- `clippy` — linter, provides `cargo-clippy` + `clippy-driver` (component `clippy`, **required**)
- `rust-docs` — std documentation (optional; included in rustup's `default` profile)
- `rust-analyzer` — editor integration (optional; `default` profile only)

`--profile minimal` installs rustc + cargo + rust-std only. **Our pin needs
`--profile minimal --component rustfmt,clippy`** (add `rust-docs` only if you want docs).
Full profile is unnecessary and slower.

## 2. Inventory first — catch every toolchain already present

Before installing anything, run this inventory and keep the output for your report. It is the
evidence base for choosing a method in §3 and for any BLOCKED claim.

```bash
# env / PATH
env | grep -iE 'rust|cargo' || true
which -a cargo rustc rustup rustfmt cargo-clippy

# conventional install locations
ls ~/.cargo/bin ~/.rustup/toolchains 2>/dev/null
ls -d /tmp/rust-toolchain \
      ~/.rustup/toolchains/* /usr/local/rustup/toolchains/* \
      /opt/rust*/toolchains/* 2>/dev/null

# bounded filesystem search for any rustc binary (widen depth if empty)
find /home /usr/local /opt /tmp -maxdepth 7 -name rustc -type f 2>/dev/null

# if rustup exists: what toolchains/components does it know?
rustup toolchain list 2>/dev/null
rustup show 2>/dev/null

# host + OS (target triple for rust-std)
uname -m && rustc -vV 2>/dev/null | grep host || cat /etc/os-release | head -3
```

Network probes (8s timeout each; empty/no-HTTP output = unreachable):

```bash
for u in https://static.rust-lang.org/dist/channel-rust-1.99.0.toml \
         https://sh.rustup.rs \
         https://github.com/rust-lang/rustup/releases; do
  echo "-- $u"; curl -sI --max-time 8 "$u" | head -2
done
```

### Inventory result at authoring time (this sandbox)

Verified by running §2 verbatim (Debian 12, x86_64):

- **No preinstalled toolchain**: no `cargo`/`rustc`/`rustup`/`rustfmt` on PATH, no
  `~/.rustup`, `~/.cargo`, `/usr/local/rustup`, `/opt/rust*`, or `/tmp/rust-toolchain`;
  bounded `find` located zero `rustc` binaries. (`/root/...` was not readable from the
  sandbox user — re-check if you run as root.)
- **apt exists but is empty**: `apt-cache policy cargo rustc` returned nothing (no package
  lists cached; sources point at `deb.debian.org`, itself unreachable here).
- **Network is host-allowlisted**: `static.rust-lang.org` and `sh.rustup.rs` → **unreachable**
  (no response within 8s). `github.com` → **reachable** (HTTP 200).
  `api.github.com/repos/rust-lang/rustup/releases/latest` answered but returned 404 in this
  environment — treat GitHub release-page downloads as the usable GitHub path, not the API.
- **Consequence**: in this sandbox class, Methods A/B (§3) cannot complete — rustup-init can be
  fetched from GitHub (Method C), but the toolchain *payload* still comes from the dist server
  (`static.rust-lang.org`), which is blocked. This is why agents refused: there was no working
  install path, not mere reluctance. §5 turns that refusal into an evidence-based procedure.

Re-run §2 on your machine — results differ per environment (hosted runners and dev machines
usually pass Method A immediately).

## 3. Install methods

Use the **first method your inventory shows can work**. All methods target the same pin and the
same layout: `RUSTUP_HOME=/tmp/rust-toolchain/rustup`, `CARGO_HOME=/tmp/rust-toolchain/cargo`.
Sandbox shells do not persist env across invocations — export in every shell session, or call
binaries by absolute path.

### Method A — standard rustup bootstrap into /tmp (needs rustup hosts reachable)

```bash
export RUSTUP_HOME=/tmp/rust-toolchain/rustup
export CARGO_HOME=/tmp/rust-toolchain/cargo
export PATH="/tmp/rust-toolchain/cargo/bin:$PATH"
if ! cargo +1.99.0 --version >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --default-toolchain none
  rustup toolchain install 1.99.0 --profile minimal --component rustfmt,clippy
fi
```

Hosts needed: `sh.rustup.rs` (installer script), `static.rust-lang.org` (toolchain payload).

### Method B — add the pin to an existing rustup (needs dist host reachable only)

```bash
export RUSTUP_HOME=/tmp/rust-toolchain/rustup   # or your existing RUSTUP_HOME
export CARGO_HOME=/tmp/rust-toolchain/cargo     # or your existing CARGO_HOME
export PATH="$CARGO_HOME/bin:$PATH"
rustup toolchain install 1.99.0 --profile minimal --component rustfmt,clippy
# use per-command (recommended; no global mutation):
cargo +1.99.0 --version
```

### Method C — GitHub-only bootstrap — **SUPERSEDED, do not use** (verified: current rustup GitHub releases publish source archives only, no binary assets; use Method E)

```bash
export RUSTUP_HOME=/tmp/rust-toolchain/rustup
export CARGO_HOME=/tmp/rust-toolchain/cargo
export PATH="/tmp/rust-toolchain/cargo/bin:$PATH"
curl -fL "https://github.com/rust-lang/rustup/releases/download/<current-release-tag>/rustup-init" -o /tmp/rustup-init
chmod +x /tmp/rustup-init
/tmp/rustup-init -y --no-modify-path --profile minimal --default-toolchain none
rustup toolchain install 1.99.0 --profile minimal --component rustfmt,clippy
```

Honest limit: rustup-init is only the bootstrapper. `rustup toolchain install` downloads the
toolchain payload from `${RUSTUP_DIST_SERVER:-https://static.rust-lang.org}`. If that host is
unreachable (as in the authoring sandbox), Method C **will fail at the payload step**. Setting
`RUSTUP_DIST_SERVER` to a mirror you can reach is permitted — record the mirror URL in your
report; the installed versions must still match the §0 pin exactly (§4).

### Method D — adopt a preinstalled toolchain (inventory found one)

If §2 found an existing toolchain whose versions match the pin:

```bash
# option 1: rustup toolchain link (makes it invocable as +name)
rustup toolchain link pinned-1.99.0 <path-to-existing-toolchain-dir>
cargo +pinned-1.99.0 --version

# option 2: direct PATH (no rustup needed)
export PATH="<path-to-existing-toolchain-dir>/bin:$PATH"
cargo --version   # must print the §0 pin
```

System packages (apt `cargo`/`rustc`, dnf/snap) are **not** pin-compliant in practice —
distro versions lag and split rustfmt/clippy into separate packages with independent versions.
They may be used for informal MSRV smoke checks only, never as §10 gate evidence.


### Method E — npm `@toolchain-bin` assembly (sandbox-proven; use this in restricted sandboxes)

Source: `HARTNESS/Unfied-model.md` §7.1 — how previous agents ran the unified-model gates
when the sandbox blocked rustup/apt. When dist hosts are unreachable but `registry.npmjs.org`
is reachable, download dtolnay's prebuilt component packages with `npm pack` and assemble
them under `/tmp/rust-toolchain`:

| Binary | npm package | Package version | Binary must report |
|---|---|---|---|
| rustc | `@toolchain-bin/rustc-1.99.0-x86_64-unknown-linux-gnu` | `1.99.0` | `rustc 1.99.0` |
| stdlib | `@toolchain-bin/rust-std-1.99.0-x86_64-unknown-linux-gnu` | `1.99.0-1` | used via sysroot `lib/` |
| cargo | `@toolchain-bin/cargo-1.99.0-x86_64-unknown-linux-gnu` | `0.100.0` | `cargo 1.99.0` (package version ≠ binary version — expected, not a mismatch) |
| rustfmt | `@toolchain-bin/rustfmt-1.99.0-x86_64-unknown-linux-gnu` | `1.10.0` | `rustfmt 1.10.0` |
| clippy | `@toolchain-bin/clippy-1.99.0-x86_64-unknown-linux-gnu` | `0.1.99` | `clippy 0.1.99` |

```bash
mkdir -p /tmp/npm-tc && cd /tmp/npm-tc
npm pack @toolchain-bin/rustc-1.99.0-x86_64-unknown-linux-gnu@1.99.0
npm pack @toolchain-bin/rust-std-1.99.0-x86_64-unknown-linux-gnu@1.99.0-1
npm pack @toolchain-bin/cargo-1.99.0-x86_64-unknown-linux-gnu@0.100.0
npm pack @toolchain-bin/rustfmt-1.99.0-x86_64-unknown-linux-gnu@1.10.0
npm pack @toolchain-bin/clippy-1.99.0-x86_64-unknown-linux-gnu@0.1.99
mkdir -p x /tmp/rust-toolchain/{bin,lib,libexec,share,etc}
for f in *.tgz; do d="x/$(basename "$f" .tgz)"; mkdir -p "$d"; tar xzf "$f" -C "$d"; done
for d in x/*/package/*/; do
  for sub in bin lib libexec share etc; do
    [ -d "$d$sub" ] && cp -a "$d$sub/." "/tmp/rust-toolchain/$sub/"
  done
done
```

**Mandatory post-assembly fixes** (verified the hard way — linking fails without them;
npm tarballs ship binaries without the execute bit):

```bash
chmod +x /tmp/rust-toolchain/bin/* /tmp/rust-toolchain/libexec/*
find /tmp/rust-toolchain/lib/rustlib -type f -path "*/bin/*" -exec chmod +x {} +
GCCLD=/tmp/rust-toolchain/lib/rustlib/x86_64-unknown-linux-gnu/bin/gcc-ld
ln -sf ../rust-lld "$GCCLD/ld.lld"; ln -sf ../rust-lld "$GCCLD/ld"
# NOTE: symlink to ../rust-lld (full lld), NOT to lld-link (wrong flavor wrapper -> garbage link errors)
```

Do **not** use generic `rust`/`rustup` npm packages — unofficial wrappers, unpinned, and
they fetch from the blocked dist server anyway. Then verify per §4. `/tmp` does not
survive sandbox recreation: re-running this method re-downloads (~221 MB) and re-assembles.

## 4. Verify (all must pass before any gate command counts)

```bash
export RUSTUP_HOME=/tmp/rust-toolchain/rustup CARGO_HOME=/tmp/rust-toolchain/cargo
export PATH="/tmp/rust-toolchain/cargo/bin:$PATH"

cargo +1.99.0 --version        # expect: cargo 1.99.0 (...)
rustc +1.99.0 --version        # expect: rustc 1.99.0 (...)
rustfmt +1.99.0 --version      # expect: rustfmt 1.10.0 ... 
cargo +1.99.0 clippy --version # expect: clippy 0.1.99 (...)
rustup +1.99.0 component list --installed
# expect to include: cargo, clippy, rust-std-<host>, rustc, rustfmt  (for toolchain 1.99.0)
rustup +1.99.0 show active-toolchain
rustc +1.99.0 -vV | grep host  # expect: host: x86_64-unknown-linux-gnu (on this platform)
```

Smoke tests (prove the toolchain actually builds and runs):

```bash
printf 'fn main() { println!("toolchain ok"); }\n' > /tmp/tc-smoke.rs
rustc +1.99.0 /tmp/tc-smoke.rs -o /tmp/tc-smoke && /tmp/tc-smoke   # expect: toolchain ok
cargo +1.99.0 new --bin /tmp/tc-smoke-proj
cargo +1.99.0 run --manifest-path /tmp/tc-smoke-proj/Cargo.toml    # expect: running + hello-world output
```

Then the repo local gate (WP prompts §10.2) — only now do these count as evidence:

```bash
cargo +1.99.0 test --offline --test meta_cognition_c9_effort -- --nocapture   # from repo root
cargo +1.99.0 test --manifest-path PERCEPTION/VISION/Cargo.toml
cargo +1.99.0 test --release --manifest-path PERCEPTION/VISION/Cargo.toml
cargo +1.99.0 clippy --manifest-path PERCEPTION/VISION/Cargo.toml --all-targets -- -D warnings
cargo +1.99.0 fmt --manifest-path PERCEPTION/VISION/Cargo.toml --check
```

Notes: `--offline` needs no network because the vision crate is std-only with zero
dependencies — *after* the toolchain exists. Version-SQL hashes/dates inside `(...)` vary by
build; check the leading `name X.Y.Z` only.

## 5. Attempt order & legitimate refusal

Agents must not refuse the toolchain step on assumption. Procedure:

1. Run §2 inventory; save output.
2. Try methods in order **A → B → C → D** (skip only those your inventory proves inapplicable,
   e.g. no rustup ⇒ skip B; no preinstalled ⇒ skip D). Record each attempt's failing command +
   stderr tail.
3. After any successful install: run §4 verification. Wrong versions ⇒ environment does not
   meet the pin; treat as failed install (reinstall cleanly — see §6), not as evidence.
4. **Legitimate BLOCKED** only when: inventory shows no compliant preinstalled toolchain AND
   every install method failed (typically: dist host unreachable). The report must attach the
   §2 inventory + probe outputs + per-method failure tails, and state which hosts were
   unreachable. "Toolchain unavailable in this sandbox, evidence attached" is an accepted
   BLOCKED outcome; silent refusal or substituting another toolchain is not.
5. Lead options on such a BLOCKED: provide a cached/preinstalled pinned toolchain (Method D),
   allow a reachable dist mirror (Method C), or amend the pin/policy. CI parity note: GitHub
   hosted runners can install toolchains (WP-15's job uses `dtolnay/rust-toolchain`), so a
   sandbox-local BLOCKED does not imply CI will fail — but §10 evidence still requires the
   local pinned run *or* an explicit lead waiver recorded in the report.

## 6. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `curl` to sh.rustup.rs / static.rust-lang.org hangs or returns nothing | Host blocked by sandbox allowlist (see §2 probes). Use Method C/D; if payload host unreachable → §5 BLOCKED with evidence. |
| `cargo: command not found` in a later shell | Env doesn't persist across sandbox shells. Re-export §3 header block every session, or use absolute paths `/tmp/rust-toolchain/cargo/bin/cargo +1.99.0 ...`. |
| `rustup toolchain install` fails midway / corrupt toolchain | Remove partials and retry: `rustup toolchain uninstall 1.99.0` then reinstall; nuclear option: `rm -rf /tmp/rust-toolchain` and redo Method A/C. |
| rustfmt/clippy missing (`error: no such command`) | Components not installed: `rustup +1.99.0 component add rustfmt clippy`, then re-run §4. |
| Version mismatch (e.g. cargo 1.89.0 prints) | Wrong toolchain selected. Always use `+1.99.0`; check `rustup show active-toolchain` and that no directory override (`rustup override list`) hijacks the repo dir. |
| `apt` cargo version ≠ pin | Expected — distro packages are not pin-compliant (§3 Method D note). |
| Disk space in /tmp | A minimal toolchain + components is ~1–2 GB unpacked. Ensure /tmp has room; clean old/partial toolchains first. |
