# `memctl` — operations console

One binary over the whole architecture. Every command maps to exactly one entry of
the capability registry, and `memctl catalog` prints that mapping.

```console
cargo build --release -p memory-systems
./target/release/memctl --help
```

In a checkout, `cargo run --release -p memory-systems --bin memctl -- <COMMAND> …` is
equivalent.

## Storage flags (accepted by every command that opens a system)

| Flag | Meaning |
|---|---|
| `--dir <DIR>` | persist all four layers under `DIR` (default: volatile, nothing written) |
| `--every-write` | with `--dir`, sync every mutation where the layer allows it |
| `--read-only` | open the short-term layer read-only (inspection only) |
| `--resume-time` | sensory recovery: freeze offline time (default: real time) |
| `--json` | emit machine-readable JSON instead of text |

## Exit codes

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | a memory operation failed; the JSON error (code, layer, retryable, message) is printed on stderr |
| `2` | usage error: unknown command, missing or malformed argument |

---

## Commands

### Discovery and observability

```console
memctl catalog                    # the complete API space, with layer/kind/durability/cost/surfaces
memctl catalog --json             # same, as JSON (the registry)
memctl openapi                    # print the OpenAPI 3.1 document
memctl openapi --write            # write Documentation/openapi.json
memctl openapi --check            # verify it matches the generator (exit 2 if stale)
memctl health [--json]            # versions, storage, paths, recovery, handle usability
memctl inspect [--json]           # counters, occupancy and generations of every layer
memctl memory [--limit N] [--json]  # every record of every layer, bounded
memctl demo [--json]              # the documented pipeline end to end
memctl observe --modality iconic --payload frame [--articulation-ms 400] [--channel 0] [--intensity 1.0]
                                  # one-call ingestion: sense → attend → STM → working memory
```

### Sensory layer

```console
memctl sense --modality iconic --payload "frame" [--channel 0] [--kind 1] [--intensity 1.0]
memctl traces --modality echoic
memctl attend                     # selection with the configured policy (no transfer)
memctl pulse                      # attention → short-term memory
```

### Short-term layer

```console
memctl enqueue --item hello --item memory [--source 42]
memctl chunks             # every resident chunk, in FIFO order
memctl chunks --head      # only the FIFO head, without removing it
memctl recall-chunks --min-retention 0.5   # resident chunks at or above a threshold
memctl rehearse --id 3
memctl distract --exposures 2
```

### Working layer

```console
memctl speak --atom parse --atom input --articulation-ms 350 [--source 7]
memctl observe-visual --atom "goal:reach-door"
memctl items [--modality phonological]
memctl executive
memctl bind --phonological 1 [--visual 2] [--long-term 99]
memctl focus --task 7 --modality visual
```

### Long-term layer

```console
memctl remember --kind semantic --key "agent/language" --value "rust"
memctl recall   --kind semantic --key "agent/language"
memctl review   --kind semantic --key "agent/language"
memctl forget   --kind semantic --key "agent/language"
memctl scan     --kind semantic --prefix "agent/" --limit 50
memctl scan     --kind episodic --start "a" --end "m" --limit 20
memctl practice  --key "skill/navigate"
memctl expose    --key "prompt/hint"
memctl condition --key "cue/light" --lambda 1.0
memctl implicit  --kind procedural --key "skill/navigate"
memctl consolidate --max-items 256
memctl consolidate-episodes
```

### Durability

```console
memctl commit          # short-term generation + sensory sync; report generations
memctl checkpoint      # compact the .ltm append log
```

---

## Worked examples

### A persistent demo run

```console
$ dir=$(mktemp -d)
$ memctl --dir "$dir" --every-write demo
sensed trace: Some(1)
attention transferred: 1
chunks admitted: [1]
working item: 1
episodes consolidated: 1
commit: CommitReport { short_term_generation: Some(2), working_generation: Some(2), long_term_generation: Some(4) }
$ ls "$dir"
memory.ltm  memory.smem  memory.stmem  memory.wmem
$ memctl --dir "$dir" health
status: ok
version: 1.0.0
storage: persistent <dir> (EveryWrite)
...
durable handles usable: true
```

### A durable fact, then a restart

```console
$ memctl --dir "$dir" remember --kind semantic --key "agent/name" --value "atlas"
stored semantic record "agent/name"
$ memctl --dir "$dir" recall --kind semantic --key "agent/name"
semantic record: value="atlas" reviews=0 consolidated=false retention=1.0000
```

`recall` after a restart shows a retention slightly below 1.0 once real time has
advanced: the law is `R = (1 + elapsed_days)^(−c)` with `c = 0.5` for an
unreviewed record.

### The registry, filtered

```console
$ memctl catalog | grep '^long_term'
long_term.open              long-term  lifecycle     power-loss  O(1)       rust:long_term, cli:inspect, POST /long-term/open
long_term.store_episodic    long-term  durable_write power-loss  O(log n)   rust:remember_episodic, cli:remember, PUT /long-term/episodic/{key}
...
```

### Machine-readable health probe

```console
$ memctl --json health | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d["status"], d["durable_handles_usable"])'
ok True
```

---

## Notes

* `memctl` opens a system, performs one operation and exits. For a persistent
  configuration that is the intended usage: locks are released on exit, so
  successive commands are safe.
* Text output is for humans and may be reflowed; **parse `--json` output** in
  scripts. The JSON shapes are those of [DATA-MODEL.md](DATA-MODEL.md).
* `catalog` and `openapi` never open a store, so they work anywhere.
