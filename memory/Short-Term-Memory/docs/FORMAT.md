# `.stmem` binary format v1

All integers are little-endian; f64 values are IEEE-754 binary64 bits LE.
Reserved bytes MUST be zero. No pointers, native structs, or host-size integers.
The file has an immutable 64-byte header followed by two equal fixed-size banks.
There are no trailing bytes. Readers validate bounds before allocation.

## Header (64 bytes)

| Offset | Type | Meaning |
|---|---|---|
| 0 | [u8;8] | `STMEM001` |
| 8 | u32 | version = 1 |
| 12 | u32 | capacity (3..9) |
| 16 | u32 | max encoded bytes per chunk (4..65536) |
| 20 | u32 | max raw items (1..256) |
| 24 | u32 | model 0 Peterson / 1 combined |
| 28 | u32 | reserved |
| 32 | f64 | temporal coefficient /s |
| 40 | f64 | interference coefficient /exposure; zero for Peterson |
| 48 | u64 | bank size = 128 + C*(64+B) + 4 |
| 56 | u32 | reserved |
| 60 | u32 | CRC32 of header bytes 0..60 |

## Bank

128-byte bank header, then C fixed slots of 64+B bytes, then a u32 CRC32 over
all preceding bank bytes. Checksum is the reflected IEEE CRC32 polynomial
0xedb88320, initial 0xffffffff, final complement (check `123456789`=0xcbf43926).
A zero bank is invalid. Every unused byte is zero (including slot padding).

Bank header: magic `STMBANK1` at 0; u64 generation at 8 (>=1), next ID at 16
(>=1), total exposure count at 24, last mutation time at 32; u32 length at 40;
u32 reserved at 44; six u64 telemetry counters starting at 48: admissions,
evictions, dequeues, rehearsals, external exposures, clears. Bytes 96..128 reserved.

Slots are serialized in FIFO order (no physical ring head on disk). First `len`
slots are occupied; others entirely zero. Occupied slot metadata: u64 ID at 0,
u64 insertion time at 8, u64 last rehearsal time at 16, u64 exposure baseline at
24, u128 opaque source token at 32, u32 item count at 48, u32 encoded byte length
at 52, bytes 56..64 reserved. Payload begins at slot+64, consists of repeated
`u32 length || raw bytes` exactly `item_count` times. No leftover encoded bytes.

Invariants: IDs strictly increase in FIFO order, each < next_id; insertion times
nondecrease and <= rehearsal time <= store mutation time; exposure baselines
nondecrease is NOT required (rehearsal can reset any entry), but each <= total.
Decoding checks canonical padding, coefficients, chunk framing and all invariants.
Both valid banks must have different generations; equal generations are rejected
as ambiguous. Generation overflow is rejected before writing.

## Commit / recovery protocol

Initial create writes header, bank 0 generation 1 (empty), zero bank 1; syncs the
file and (Unix) parent directory. Each subsequent commit builds a complete bounded
bank in RAM, writes it at the inactive bank offset, then syncs the file. Never
updates the active bank or header. Reopen verifies each bank separately, selecting
the highest valid generation. An invalid bank is reported, not silently repaired;
the next successful commit overwrites it. Corruption of the immutable header,
wrong file length, or two invalid banks fails closed. Integrity is not authenticity;
checksums cannot detect an intentionally forged file or every possible collision.
