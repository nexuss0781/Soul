# `.ltm` binary format, version 1

Design goals: per-commit cost proportional to the change (`O(delta)` bytes,
not `O(n)`), crash-safe recovery of the highest valid generation, bounded
hostile-input decoding, and compaction without generation rewinds.

## File layout

```
+--------------------+  offset 0
| header (96 bytes)  |
+--------------------+  offset 96
| batch record #1    |
| batch record #2    |
| ...                |        append-only between checkpoints
+--------------------+  EOF
```

A freshly created file is exactly the 96-byte header. A checkpointed file is
the header plus one or more full-snapshot batch records. All integers are
little-endian; there is no other encoding freedom.

## Header (96 bytes)

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 8 | magic `LTMMEM01` |
| 8 | 4 | format version, u32 = 1 |
| 12 | 4 | header length, u32 = 96 |
| 16 | 8 | generation of the last batch present when the header was written |
| 24 | 8 | number of batch records in the file at that moment |
| 32 | 8 | `last_mutation_ns` clock at that moment |
| 40 | 52 | reserved, must be zero |
| 92 | 4 | CRC-32/IEEE (poly `0xEDB88320`) of bytes 0..92 |

Header validation is exact: magic, version, length, zero-reserved and
checksum. Any mismatch refuses the open with `Corrupt`.

The generation/batch-count pair defines the expected generation of the first
batch in the file: `first_gen = generation - batch_count + 1` (fresh create:
0 - 0 + 1 = 1). Each following batch must be exactly `previous + 1`. A
nonconsecutive generation is `Corrupt` (never silently skipped).

## Batch record

```
tag         u8    = 'B' (0x42)
payload_len u32          bytes of <payload>
payload:
  generation u64
  now        u64          clock at commit (monotonic across batches)
  stats      7 x u64      explicit_stores, reviews, consolidations, forgets,
                          practices, primes, trials (absolute, saturating)
  entry_count u32
  entries    entry_count x entry
crc32       u32          CRC-32/IEEE of [tag .. end of payload)
```

Total record length is `5 + payload_len + 4`. `payload_len` must be
`<= MAX_BATCH` (16 MiB); a transaction whose diff would exceed it is rejected
at commit time (`Invalid`), and checkpoints split the snapshot into
`CHUNK_TARGET`-sized (8 MiB) batch records that continue the generation
sequence. Checksum mismatch, truncated records, trailing bytes, entry-count
inconsistency and out-of-order entries are all `Corrupt`.

## Entries

Canonical order is `(branch, key_bytes)` strictly increasing, where branch
ordinals are episodic=1, semantic=2, procedural=3, priming=4,
conditioning=5. A batch may contain each `(branch, key)` at most once.

| Tag | Entry | Layout after tag |
| --- | --- | --- |
| 1 | episodic upsert | key_len u16, key, value_len u16, value, created u64, last_review u64, reviews u64, consolidated u8 (0/1) |
| 2 | semantic upsert | same as tag 1 |
| 3 | procedural upsert | key_len u16, key, practices u64, created u64, last_practice u64 |
| 4 | priming upsert | key_len u16, key, exposures u64, created u64, last_prime u64 |
| 5 | conditioning upsert | key_len u16, key, strength_bits u64 (IEEE f64), trials u64, created u64, last_trial u64 |
| 6 | episodic delete | key_len u16, key |
| 7 | semantic delete | key_len u16, key |
| 8 | procedural delete | key_len u16, key |
| 9 | priming delete | key_len u16, key |
| 10 | conditioning delete | key_len u16, key |

Semantic validation on decode (all enforced, all `Corrupt` on violation):

- key length 1..=256, value length 0..=1024;
- `created <= last_review <= now` for explicit records;
- `reviews == 0` implies `last_review == created`;
- `practices/exposures/trials >= 1`; implicit `created <= last_* <= now`;
- conditioning strength is finite and within `[0, 1]`;
- batch `now` is nondecreasing against the previous batch (or the header);
- batch stats fields are nondecreasing against the previous batch (or zero);
- entries are in canonical order with no duplicates.

These bounds make hostile or truncated payloads bounded work: nothing is
allocated proportional to untrusted lengths beyond `MAX_BATCH`, and every
record is revalidated even though the writer is trusted.

## Commit protocol (transaction)

1. Run the host closure on a private candidate `Memory` clone. Closure
   errors/panics change nothing.
2. Publish gate: candidate clock and telemetry must not regress; a wholesale
   replacement of the candidate is detected (instance tag) and either given a
   full diff or rejected.
3. Diff candidate against committed state through the change journal
   (bounded touched-key set, full-store comparison on overflow, `clear`, or
   replacement). No diff and no clock/telemetry movement commits nothing.
4. Encode one batch, `seek` to the file end offset, write, `sync_all`.
5. Update RAM state, generation, end offset. Any I/O error at step 4 poisons
   the handle (`Poisoned`): the bytes on disk are unknown, so the handle
   refuses further work; reopening recovers the highest valid generation.

Torn commits (power loss mid-write) leave a partial tail that fails the
checksum, so recovery truncates it and reports `degraded` with
`truncated_bytes`.

## Recovery (open)

1. Lock the file exclusively (`Busy` when another handle exists).
2. Validate the header.
3. Stream batches sequentially from offset 96, validating everything above,
   applying entries, clock and telemetry.
4. If the first unreadable region is at the tail and nothing valid follows
   (bounded resynchronization scan, at most 4096 attempts within 64 MiB),
   truncate the tail, sync, and report degraded health.
5. Damage followed by any later valid batch means mid-log corruption:
   refuse with `Corrupt` — truncation would destroy data.

## Checkpoint (compaction)

1. Encode the full state as snapshot batch records split at 8 MiB, with
   generations continuing the sequence (`generation+1 ... generation+n`).
2. Write a new header (generation = last snapshot batch, batch_count = n,
   last_mutation = current clock) plus the batches to a temp file in the same
   directory; `sync_all`; sync the parent directory (Unix).
3. `rename` the temp file over the live path. On Unix the exclusive lock is
   held on the temp inode and follows the rename. On Windows the live handle
   must be released first; a cooperating-writer quiesce is the host's
   responsibility there.
4. Crash windows: before rename, the original file is intact; after rename,
   the new file is complete. Generations never rewind.

Reference sizes: empty file = 96 bytes; the benchmark's post-checkpoint file
for 2,000 semantic records is 88,181 bytes.
