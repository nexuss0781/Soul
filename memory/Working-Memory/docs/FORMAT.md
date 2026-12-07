# `.wmem` format v1

All integers are unsigned little-endian. There are no native pointers, floats,
platform `usize` values, UTF-8 constraints or Rust struct dumps. Exact file size:
**32,832 bytes**. Readers reject any other size before allocating file contents.
All unused/padding bytes must be zero; decoding re-encodes a selected candidate
and requires byte-for-byte canonical equality after semantic validation.

## Immutable file header (64 bytes)

| Offset | Bytes | Value |
|---:|---:|---|
| 0 | 8 | ASCII `WMEM0001` |
| 8 | 4 | format version = 1 |
| 12 | 4 | bank size = 16,384 |
| 16 | 44 | reserved zero |
| 60 | 4 | CRC-32/IEEE of bytes 0..60 (end exclusive) |

Header validation requires exact v1 bytes. Header corruption rejects the file;
the independent banks do not substitute for a valid format/version header.
Bank 0 begins at offset 64; bank 1 at offset 16,448.

## Each bank (16,384 bytes)

| Offset | Bytes | Meaning |
|---:|---:|---|
| 0 | 8 | ASCII `WMBANK01` |
| 8 | 8 | commit generation, nonzero |
| 16 | 4 | payload byte length ≤ 16,356 |
| 20 | 4 | reserved zero |
| 24 | payload length | encoded engine |
| following | variable | zero padding through offset 16,380 |
| 16,380 | 4 | CRC-32/IEEE of bank bytes 0..16,380 |

CRC uses reflected polynomial `0xedb88320`, initial/final XOR `0xffffffff`;
`123456789` → `0xcbf43926`. CRC detects accidental damage, not malicious tampering.

## Engine payload, sequential encoding

1. Eight u64 values: last mutation ns, next item ID, next binding ID,
   admissions, evictions, rehearsals, updates, invalidations.
2. u8 inhibition mask (bit 0 PL, bit 1 visual, bit 2 EB; remaining bits zero).
3. Focus task then partner task: u8 presence (0/1), and if present u64 task ID
   then u8 modality (0 PL, 1 visual). Absent fields consume only the presence byte.
4. Four PL slots then four visual slots, each u8 presence. If present:
   - u64 item ID, u128 source provenance;
   - u64 created ns, u64 refreshed ns, u64 articulation ns;
   - u8 atom count (1..4);
   - for each active atom: u16 length (0..256), then exactly that many bytes.
5. Four EB slots, each u8 presence. If present: u64 binding ID, u64 created ns,
   u64 PL ID or zero, u64 visual ID or zero, u128 LTM token or zero.

There are no bytes for absent records, unused atoms or inactive optional tasks.
There must be no trailing engine payload bytes. All presence tags are exactly
zero or one. Bounded slice reads precede every integer/record access. Lengths
never control allocation. Maximum legal state fits comfortably in one bank.

## Semantic checks

Records are compact oldest-first (no nonempty slot after a hole), IDs are
nonzero, ordered within each store and below next-ID high-water marks. Item IDs
are unique across modalities. Created ≤ refreshed ≤ engine time; PL duration is
positive and total ≤2s; visual duration is zero. Binding timestamps cannot
precede their referenced sources, and all local references must resolve in the
correct store. Bindings are nonempty. Next-ID counters cannot be zero. Task IDs
are nonzero, scheduled modalities cannot be inhibited, and an optional partner
requires focus with a different identity/modality. Padding and optional encoding
are canonical. Telemetry is informational, not an authorization mechanism.

## Commit and selection protocol

- Create with `create_new`: complete header, generation 1 in bank 0, all-zero bank
  1, then file `sync_all`; also parent-directory sync on Unix. Creation uses Unix
  mode 0600 (subject to umask); Windows inherits directory ACLs.
- Under the held exclusive file lock, encode a complete candidate at generation
  +1, write it over the inactive bank, and `sync_all`. Only then publish candidate
  RAM and active-bank metadata. No growing log, pointer flip, rename, or truncation.
- On open, validate each bank independently. Select the highest valid generation.
  If both are valid, generations must differ by exactly one; ties/gaps reject.
  A sole valid bank is accepted with degraded health, except the initial bank-0
  generation-1 + unused-zero-bank-1 case. Neither valid means corruption.
- A successful transaction after degraded recovery rewrites the damaged inactive
  bank and restores redundancy. A failed I/O poisons the handle: reopen is mandatory
  because a complete new bank may have reached disk even when sync returned error.

The protocol assumes normal local-filesystem sync/write/locking semantics, an
intact immutable header, and that writing one bank does not damage the other.
It is not protection against full-device loss, arbitrary multi-bank corruption,
malicious writers bypassing locks, or storage that lies about flush completion.
