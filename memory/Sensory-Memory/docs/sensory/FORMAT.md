# The `.smem` binary format — version 1.0

Status: **stable**. This document is the normative spec. Its executable form is
`crates/sensory-memory/src/persist/format.rs`. If the two ever disagree, that's
a bug.

A `.smem` file holds the state of one canonical sensory memory system
(Vol. I, Def. 2.3): three independent ring buffers (iconic, echoic, haptic) and
the parameters `(C, τ, ε)` of each. The format was designed for this system and
nothing else. Every design choice follows from one of the paper's theorems:

| Property | Origin | Format consequence |
|---|---|---|
| Bounded footprint (Thm 4.7) | `O(Σ C_m)` memory | **The file size is constant.** It depends only on parameters, never on how many stimuli were ever registered. |
| O(1) insert (Thm 4.5) | `B[h] ← s; h ← (h+1) mod C` | **An insert is one positional write** of exactly one slot. No log, no compaction, no index update. |
| Eviction by overwrite (Def 2.4) | the oldest item is replaced | The new trace overwrites the oldest slot in place. A crash during that write can only damage the trace that was being evicted anyway. |
| Ring state is `(h, len)` | Def 2.4 | **No head pointer is stored.** Each slot records its trace's global sequence number, and recovery rebuilds `h` and `len` in `O(C)`. This means no mutable metadata can contradict the data. |
| Retrievability `A(t) ≥ ε` (Axiom 3.4) | `t ≤ t₀ + τ ln(A₀/ε)` | Each slot stores a precomputed **deadline**. A read-time check is one integer compare, with no `exp()`. |

## 1. Conventions

- All integers are **little-endian**. Floating-point values are IEEE-754
  binary32/binary64, stored as their bit patterns.
- Timestamps are `u64` **nanoseconds** on the sensory timeline. With the default
  `SystemClock` this is the UNIX epoch.
- Checksums are **CRC-32C** (Castagnoli, polynomial `0x1EDC6F41`, reflected
  `0x82F63B78`, init `0xFFFFFFFF`, final xor `0xFFFFFFFF`). Check value of
  `"123456789"` = `0xE3069283`.
- Recommended file extension: `.smem`. Recommended MIME type:
  `application/x-sensory-memory`.

## 2. File layout

```text
offset 0                      Superblock                      4096 bytes
offset R_iconic (= 4096)      Region[iconic]   C_iconic × stride_iconic
offset R_echoic               Region[echoic]   C_echoic × stride_echoic
offset R_haptic               Region[haptic]   C_haptic × stride_haptic
offset file_size              (end of file)

slot (stride bytes):  SlotHeader (64) ‖ payload (payload_len) ‖ unused/stale bytes
stride = align_up(64 + max_payload, 64)
```

Writers lay out regions contiguously in modality-id order. Readers must **not**
assume that. They locate regions only through the descriptors (§3.2), and they
must reject descriptors whose regions overlap or extend past `file_size`.

Canonical layout with the default payload sizes (64 KiB / 16 KiB / 4 KiB):

| Region | C | stride | offset | length |
|---|---|---|---|---|
| iconic | 12 | 65 600 | 4 096 | 787 200 |
| echoic | 5 | 16 448 | 791 296 | 82 240 |
| haptic | 6 | 4 160 | 873 536 | 24 960 |
| **file** | | | | **898 496 bytes**, forever |

## 3. Superblock (offset 0, 4096 bytes)

The superblock is written **once**, at creation, and is never modified after
that. Because it's immutable, it can't be torn by a later crash.

### 3.1 Header

| Offset | Size | Type | Field | Value / meaning |
|---|---|---|---|---|
| 0 | 8 | bytes | `magic` | `89 53 4D 45 4D 0D 0A 1A` (`\x89SMEM\r\n\x1A`) |
| 8 | 2 | u16 | `version_major` | `1`. Readers reject other majors. |
| 10 | 2 | u16 | `version_minor` | `0`. Readers accept any minor (see §6). |
| 12 | 4 | u32 | `superblock_size` | `4096` |
| 16 | 8 | u64 | `file_size` | total size the file must have |
| 24 | 8 | u64 | `created_unix_ns` | creation time |
| 32 | 16 | bytes | `store_uuid` | random RFC 4122 v4 identifier |
| 48 | 4 | u32 | `flags` | feature flags, `0` in v1.0 |
| 52 | 2 | u16 | `descriptor_count` | `3` in v1.0 |
| 54 | 2 | u16 | `descriptor_size` | `64`. Readers accept `≥ 64` and ignore the tail. |
| 56 | 8 | — | reserved | zero |
| 64 | `count × size` | — | descriptor table | §3.2 |
| … | | — | reserved | zero |
| 4092 | 4 | u32 | `superblock_crc` | CRC-32C of bytes `[0, 4092)` |

The magic number follows the PNG convention. The non-ASCII first byte catches
7-bit transfers, `\r\n` catches newline translation, and `\x1A` stops `type`
on DOS.

### 3.2 Region descriptor (64 bytes)

| Offset | Size | Type | Field | Constraint |
|---|---|---|---|---|
| 0 | 1 | u8 | `modality_id` | 0 iconic, 1 echoic, 2 haptic. Unknown ids are **ignored**. |
| 1 | 1 | — | reserved | 0 |
| 2 | 2 | u16 | `slot_header_size` | must be `64` |
| 4 | 4 | u32 | `capacity` | `C`, `1 ≤ C ≤ 65 536` |
| 8 | 4 | u32 | `max_payload` | `≤ 16 MiB` |
| 12 | 4 | u32 | `slot_stride` | multiple of 64, `≥ align_up(64 + max_payload, 64)` |
| 16 | 8 | u64 | `region_offset` | multiple of 64, `≥ 4096` |
| 24 | 8 | f64 | `tau` | `τ` in seconds, finite, `1e-6 ≤ τ ≤ 1e6` |
| 32 | 8 | f64 | `epsilon` | `ε`, `0 < ε < 1` |
| 40 | 24 | — | reserved | zero |

Each known modality must appear exactly once. Region length is
`capacity × slot_stride`.

The capacity limit of 65 536 is the *format* limit (`CapacityPolicy::Extended`).
Under the default `CapacityPolicy::Specification`, the library refuses to
create stores with `C_m` above the Thm 4.4 bounds (12 / 5 / 6).

## 4. Slots

Slot `i` of region `m` begins at `region_offset_m + i × slot_stride_m`.

### 4.1 Slot header (64 bytes)

| Offset | Size | Type | Field | Meaning |
|---|---|---|---|---|
| 0 | 4 | u32 | `header_crc` | CRC-32C of header bytes `[4, 64)` |
| 4 | 1 | u8 | `modality_id` | must equal the owning region's id |
| 5 | 1 | u8 | `slot_version` | `1` |
| 6 | 2 | u16 | `flags` | bit 0 `ATTENDED`. Other bits are reserved and preserved. |
| 8 | 8 | u64 | `seq` | global trace id, `≥ 1`. `0` = tombstone. |
| 16 | 8 | u64 | `onset` | `t₀` (ns) |
| 24 | 8 | u64 | `deadline` | last instant with `A(t) ≥ ε` (ns) |
| 32 | 4 | u32 | `channel` | sensor channel |
| 36 | 2 | u16 | `kind` | application-defined content type |
| 38 | 2 | — | reserved | 0 |
| 40 | 4 | f32 | `intensity` | `A₀ ∈ (0, 1]` |
| 44 | 4 | u32 | `payload_len` | `≤ max_payload` |
| 48 | 4 | u32 | `payload_crc` | CRC-32C of the payload bytes |
| 52 | 12 | — | reserved | zero |

The payload follows immediately at slot offset 64. Bytes after
`64 + payload_len` within the stride are unspecified. They can hold stale data
from an earlier, longer trace, and readers ignore them.

### 4.2 Deadline

The deadline is computed by the writer at registration time:

```text
deadline = onset + floor( τ · ln(A₀ / ε) · 10⁹ )      (ns)
```

A trace is **retrievable at `t`** iff `onset ≤ t ≤ deadline`. With `A₀ = 1`, this
is exactly Thm 4.3: `T = −τ ln ε` (1.1513 s / 6.9078 s / 3.6841 s).

Activation is never stored. It is a pure function `A(t) = A₀·e^{−(t−t₀)/τ}`, so
storing it would be redundant and would go stale.

### 4.3 Slot classification (normative)

A reader classifies every slot as one of:

1. **Empty**: all 64 header bytes are zero (never written).
2. **Corrupt**: `header_crc` mismatch, or `modality_id`/`slot_version` mismatch.
3. **Tombstone**: valid header with `seq = 0` (explicitly forgotten, or erased
   after decay by `forget_expired`).
4. **Corrupt**: `intensity ∉ (0, 1]` or not finite, `payload_len > max_payload`,
   `deadline < onset`, `deadline − onset > τ·ln(1/ε)·10⁹ + 1`, or
   `payload_crc` mismatch.
5. **Occupied**: everything else.

Corrupt slots are treated as empty. They're counted and reported, never fatal.

## 5. Write protocol and crash safety

**Creation.** The writer creates a temporary sibling `<name>.tmp-<pid>-<ns>`,
takes an exclusive lock on it, sizes it to `file_size` (all slots zero = empty),
writes the superblock, and `fsync`s. It then publishes the file atomically, by
hard link (which never clobbers an existing file) or, failing that, by rename.
Finally it `fsync`s the directory. A crash leaves either no store or a complete,
valid one.

**Insert.** In a ring, the slot to write is the head `h`. The writer encodes
`header ‖ payload` into the in-memory slot image and issues **one positional
write** (`pwrite`) of `64 + payload_len` bytes at the slot's offset. Then it
applies the durability policy:

| Policy | `fdatasync` |
|---|---|
| `Buffered` | only on `flush()`/close. Survives process crashes, not power loss. |
| `Periodic(d)` (default 100 ms) | at most once per `d`, piggy-backed on writes, plus on flush/close |
| `EveryWrite` | after every write |

**Metadata updates** (`ATTENDED` flag, tombstones, `Resume` rebasing) rewrite
the 64-byte header only.

**Why a torn write is harmless.** Header and payload are sealed by independent
CRCs, so a partially written slot fails classification (§4.3) and is treated as
empty. The slot being written held the *oldest* trace of its ring. Under
Def 2.4, that trace was being evicted anyway, and every other slot is untouched.
**At most one trace per modality can be lost to a crash, and it's always the
one already being displaced.** The test suite verifies this with torn headers,
torn payloads, 300 rounds of random bit-flips, truncation, superblock damage,
and a real `abort()` of a writer process mid-stream.

**Locking.** Writers hold an exclusive advisory lock (`flock` / `LockFileEx`) for
the store's lifetime. Read-only opens take a shared lock. Forensic tools
(`smem inspect`, `smem verify`) take no lock and never write.

## 6. Recovery algorithm

```text
for each modality m:
    read region m (bytes past physical EOF read as zeros)
    for i in 0..C:  classify slot i (§4.3)
    newest  = argmax_{occupied i} seq_i
    h       = (newest + 1) mod C
    len     = 1 + max { k : slot (h − 1 − k) mod C is occupied }   (0 if none)
next_id = 1 + max seq over all regions
```

The cost is `O(C)` per modality, which is `O(1)` in the input size. Slots don't
need to be contiguous in age: a tombstoned or corrupt slot inside the ring is
just a hole, and `get(k)` skips nothing. Instead, it reports `k` as not
retrievable, exactly like a decayed trace.

**Truncated files.** If the physical size is below `file_size`, the missing
bytes read as empty slots. A writable open re-extends the file. Truncation
below 4096 bytes, or any superblock damage, is a hard `Corrupt` error, because
the parameters `(C, τ, ε)` would be unknowable.

**Recovery policies** (the file format is the same for both):

- `RealTime`: time kept flowing while the system was offline, so traces whose
  deadline passed are simply not retrievable. This is the physically faithful
  default.
- `Resume`: offline time is frozen. With `shift = now − max(onset)`, every
  occupied slot's `onset` and `deadline` are increased by `shift`, and the
  headers are rewritten. A crash in the middle of a rebase leaves a mix of
  shifted and unshifted headers, each one individually valid. The next `Resume`
  open rebases relative to the newest onset, so traces that weren't shifted
  just appear older. No data is corrupted.

## 7. Compatibility rules

- **Major version** change: incompatible. Readers must refuse.
- **Minor version** change: only additive. New descriptor types use new
  `modality_id`s (old readers skip them), `descriptor_size` may grow (readers
  read the first 64 bytes), and new flag bits may appear (readers preserve them).
- Every reserved field is written as zero and ignored on read.
- **Parameter mismatch.** By default (`ParamPolicy::Strict`), opening a store
  whose stored `(C, τ, ε, max_payload)` differ from the requested ones fails
  with `IncompatibleParameters`. `ParamPolicy::AdoptStored` uses the stored
  parameters instead.

## 8. Inspecting a file

```console
$ smem inspect agent.smem            # human-readable, lock-free
$ smem inspect agent.smem --json     # machine-readable
$ smem verify agent.smem             # exit 2 if any slot is corrupt
$ xxd -l 64 agent.smem
00000000: 8953 4d45 4d0d 0a1a 0100 0000 0010 0000  .SMEM...........
```
