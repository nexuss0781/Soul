# Text Perception Specification — Absolute Signal, Discovered Symbols

**Status:** Draft contract
**Modality:** text (first channel) — one sample per character, delivered as bytes
**Surface:** an absolute signal with no type, no interpretation, no meaning
**Scope:** character-level perception only; no words, no semantics, no grammar
**Depends on:** nothing (standalone module); feeds `active_inference` as an observation source
**Last updated:** 2026-12-08

---

## 0. The two invariants

> **The system is never given an alphabet.**
> **The system is never given a type.**

No character table. No `char`. No codepoint semantics. No normalization. No case
folding. No whitespace rules. No dictionary. No tokenizer. No labels.

The system receives raw signals, in time, and must build its own inventory of
symbols from what it actually meets.

---

## 1. Purpose

The infant needs a text channel. Before it can hear words it must have **symbols** —
stable integer handles for the signals it perceives.

The modality is text, and it stays text. But the *surface* is not text-shaped. The
system is not handed a `char`, because a `char` already carries a decision: that
this signal is a character, that it has a code, that its code is its identity.
That decision is not the system's to receive. It must receive **bytes** and decide
identity itself.

This is why the surface is an **absolute signal**: the most primitive thing a
channel can deliver, with no type attached. Text is the first channel to produce
it. Audio, touch, or image rows could later produce the same type without this
module changing — that is the point of starting absolute.

The output is a stream of **discovered symbols**: one stable handle per distinct
signal the system has encountered. A symbol means nothing. It is a handle, not a
concept.

This is **signal identity discovery**, not character recognition. With an absolute
surface, "is this the same signal as before" is the whole question, and the system
answers it from experience.

---

## 2. Scope

### In scope

- An absolute sensory surface: an untyped byte signal per sample.
- Discovery of the symbol inventory from the stream, not from a shipped table.
- A total, exact, permanent mapping from signal to symbol id.
- Novelty: an unseen signal becomes a new symbol, never an error.
- Stable, persistent symbol ids that survive restart.
- No special treatment for any signal — space, digits, and punctuation are
  allocated exactly like letters.
- Tests that prove the inventory is discovered and that no help is present.
- A surface that other channels can reuse without changing this module.

### Out of scope

- Words, whitespace semantics, punctuation semantics, or any segmentation.
- Case folding, accent folding, canonical equivalence, or any equivalence the
  system was not taught.
- Unicode normalization (NFC/NFKC/NFKD) or category lookup.
- Decoding bytes into characters. This module never decodes.
- Grammar, syntax, or sequences longer than one sample.
- Meaning, reference, or grounding.
- Combining marks, grapheme clusters, and bidirectional layout.
- Any neural network or pretrained model.
- Any external crate for serialization or hashing.

---

## 3. The no-help rule

The following are **forbidden** in this module and in anything it calls.

| # | Forbidden | Why it is help |
|---|---|---|
| H-1 | A shipped alphabet or character table | Tells the system which symbols exist |
| H-2 | Unicode normalization, NFC/NFKC, or category lookup | Tells it which inputs are equivalent |
| H-3 | Case folding (`A` → `a`) | Answers an equivalence it was not asked |
| H-4 | Whitespace rules, word splitting, punctuation rules | Imposes structure it did not perceive |
| H-5 | A lexicon, dictionary, or stopword list | Imposes language it did not learn |
| H-6 | Labels or any supervision | Directly answers the question |
| H-7 | Pretrained weights or an external model | Answers it elsewhere |
| H-8 | Branches on specific signal values (`if bytes == b" "`) | Encodes the answer by hand |
| H-9 | A pre-declared vocabulary or tokenizer | Replaces discovery with configuration |
| H-10 | A typed surface (`char`, `String`, `u32` codepoint) | Carries a decision the system should make |

### Allowed

Only what the channel and time provide:

| # | Allowed | Why it is not help |
|---|---|---|
| A-1 | The raw bytes of one sample | This is the signal of the channel |
| A-2 | The channel's sample framing | Where a sample starts and ends is a sensor property |
| A-3 | Temporal order and repetition | The structure of experience, not of language |
| A-4 | A capacity bound on symbols and sample size | A resource limit, like working memory |
| A-5 | Persistence across runs | Memory, not knowledge |

The line is: **the channel may say where a sample begins and ends; it may not say
what the sample is, nor which samples are equivalent.**

---

## 4. Definitions

| Term | Meaning |
|---|---|
| **Signal** | One untyped sample: a byte vector, exactly as delivered |
| **Symbol** | A discovered identity handle; an integer with no meaning |
| **Inventory** | The set of symbols the system has discovered so far |
| **Mapping** | The permanent, exact function from signal to symbol |
| **Novel** | A signal that has no symbol yet |

**Ids are arbitrary. The mapping is the knowledge.** Two runs that assign
different numbers to the same signals have learned the same thing.

---

## 5. Sensory surface

### 5.1 Signal

```rust
/// The absolute signal: the most primitive thing the system can receive.
/// No type, no modality, no interpretation.
pub struct Signal {
    bytes: Vec<u8>,
}
```

- One sample per `Signal`. The bytes are exactly what the channel delivered.
- **The signal has no other fields.** No channel tag, no type, no position, no
  label. A test asserts this structurally: the struct's only field is `bytes`.
- The bytes are not decoded, trimmed, normalized, or filtered.

### 5.2 Framing is a channel property

The channel decides where a sample begins and ends. This module never segments.

- **Text channel (the first):** one sample = the UTF-8 bytes of one character.
  `a` → `[0x61]`, `é` → `[0xC3, 0xA9]`, space → `[0x20]`.
- **Future channels:** audio might define one sample = one frame of N samples;
  touch might define one sample = one reading. Same `Signal` type, same module,
  different framing.

Framing is declared by the channel and recorded in the channel's own contract. It
is not information the perception layer reasons about.

### 5.3 No decoding

The module never converts bytes to characters. It does not know that `[0x61]` is
`a`, or that `[0x20]` is a space. It knows only: this byte vector, or a different
one.

### 5.4 What arrives

A stream of signals, in order, one per time step:

```
signal, signal, signal, ...
```

There is no separator with special meaning. A space is a signal like any other.

### 5.5 Invalid input

Any byte vector is valid. There is no malformed signal at this layer, because
there is no expected structure. A channel that cannot frame its input must reject
it before this module.

This includes the **empty vector**. A channel may deliver an empty sample, and it
becomes a symbol like any other (§8.3). It is not an unknown, missing, or
malformed signal.

---

## 6. Requirements

### T-01 — Identity is exact and total

Every occurrence of the same byte vector maps to the same symbol, for the whole
life of the system. Every signal that has ever been seen has exactly one symbol.
There are no context-dependent symbols.

### T-02 — The inventory is discovered, never declared

No signal exists as a symbol until the system has met it. The initial inventory is
empty. There is no seed alphabet, no reserved range, and no "unknown" token.

### T-03 — Novelty is a symbol, never an error

A signal with no symbol creates one. It must never panic, never return `None`, and
never be folded into an existing symbol.

### T-04 — Ids are stable and monotone

Symbol ids are allocated in first-seen order, never reused, and never renumbered.
Persistence preserves them exactly.

### T-05 — A symbol has no meaning

The module assigns no semantic, phonetic, orthographic, or affective value to any
symbol. No signal is privileged. Symbol `0` is simply the first signal seen.

### T-06 — The mapping is order-independent

Given the same signals in a different order, the system may assign different ids,
but must produce the same signal-to-symbol **bijection**: no signal split, no two
signals merged.

### T-07 — The surface is modality-agnostic

The module's behavior depends only on `bytes` and `at_ns`. Nothing in it may
reference text, characters, or any other channel. A new channel must be able to
feed it without a code change.

---

## 7. The only allowed prior

> **Experience repeats, and a channel delivers a small inventory of distinct
> samples in practice.**

That is the entire prior. It is not a language prior, not a case prior, not a
whitespace prior, not a modality prior.

Everything else — which signals exist, how often, and what they mean — must come
from the stream.

---

## 8. Mechanism

The mechanism is one line. The difficulty is everything the module is forbidden
to do.

### 8.1 Allocation

For each incoming signal `s`:

1. Look up `s.bytes` in the mapping.
2. If present, return its symbol and increment its exposure count.
3. If absent, allocate the next id, insert the mapping, and return it with
   `novel = true`.

Ties cannot occur: the mapping is a function over exact byte vectors.

### 8.2 No threshold, no distance

Signals are discrete. There is no tolerance to learn and no similarity to
estimate. Two signals are the same if and only if their bytes are equal. Any
attempt to blur that — a distance over bytes, a fuzzy match — is help and is
forbidden.

### 8.3 Capacity

Two declared bounds:

- **Symbols:** `u16` ids, so at most 65,536 symbols (`0..=65_535`).
- **Sample size:** `0..=64` bytes per signal.

The empty signal is valid: it is a symbol like any other, discovered on its first
occurrence and persisted with length `0`. It is not an "unknown" or "missing"
sentinel and carries no meaning. Bounding it out would create a third,
undocumented capacity condition; accepting it keeps `perceive` total over the
whole surface (§5.5).

Exceeding either bound returns a declared error and stops the stream. The module
must never drop, merge, or recycle a symbol to make room.

### 8.4 What is learned

Only the inventory: which signals exist, in what order they were first met, and
how often they recur. Nothing else. In particular, **no equivalence beyond exact
identity is learned here.**

Discovering that `[0x41]` and `[0x61]` belong together, that `[0xC3,0xA9]` and
`[0x65,0xCC,0x81]` are the same letter, or that space behaves differently from a
letter, is a later, sequence-level stage. It is not permitted here, because doing
it would require a prior the system has not earned.

---

## 9. Symbol table and persistence

Symbols are a new persistent data class, so they get their own format and their
own file, per the per-store rule in `SPECS/memory.md` §9.

### 9.1 Layout

```
<artifact-root>/memory/symbols.sym
```

### 9.2 Format `SYM1`

Little-endian, no padding, no external serialization crate.

| Field | Type | Notes |
|---|---|---|
| magic | `[u8; 4]` | `b"SYM1"` |
| version | `u16` | `1` |
| flags | `u16` | reserved, `0` |
| count | `u32` | number of records |
| created_ns | `u64` | first write |
| records | `count ×` record | see below |

Record:

| Field | Type | Notes |
|---|---|---|
| id | `u16` | stable symbol id |
| len | `u16` | signal length in bytes, `0..=64`; `0` is the valid empty signal |
| bytes | `[u8; len]` | the discovered signal |
| exposures | `u32` | times seen |
| first_ns | `u64` | first exposure |
| last_ns | `u64` | most recent exposure |

### 9.3 Rules

- The file is written atomically: temp file, flush, rename.
- Loading validates magic, version, `count`, every `len`, and total length before
  allocating.
- Loading rejects a file with duplicate ids or duplicate signal bytes; the mapping
  is required to be a bijection.
- Empty signals round-trip as `len = 0`. No length is inferred, repaired, or
  normalized on load.
- Ids are contiguous from `0` in first-seen order; a gap is corruption. This
  module never retires.
- The manifest gains a `symbols` entry when this module is wired into `SoulModel`.

---

## 10. API contract

```rust
pub type SymbolId = u16;

pub struct TextPerception {
    // mapping: signal bytes -> symbol, grown by discovery; no alphabet
}

pub struct Perceived {
    pub symbol: SymbolId,   // discovered handle
    pub novel: bool,        // a new symbol was created
    pub exposures: u32,     // times this signal has now been seen
}

impl TextPerception {
    pub fn new() -> Self;                                       // empty inventory
    pub fn perceive(&mut self, signal: &Signal, at_ns: u64) -> Result<Perceived, TextError>;
    pub fn symbol_count(&self) -> usize;
    pub fn signal_of(&self, id: SymbolId) -> Option<&[u8]>;     // for logs only
    pub fn id_of(&self, bytes: &[u8]) -> Option<SymbolId>;
    pub fn to_bytes(&self) -> Vec<u8>;
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, TextError>;
}
```

`perceive` is total except for the declared capacity bounds: every signal produces
a `Perceived`.

---

## 11. Growth without changing this module

This is the reason the surface is absolute rather than typed.

| Channel | Sample framing | Change to this module |
|---|---|---|
| Text | one character's UTF-8 bytes | none |
| Audio | one frame of N samples | none |
| Touch | one reading | none |
| Image row | one row of pixels | none |

A new channel only needs to produce `Signal`s. The inventory grows. The type, the
mapping, and the persistence format do not change.

If two channels ever deliver byte-identical signals, the system will honestly
conclude they are the same signal. Keeping channels apart is therefore the
channel's job — by framing them differently — not this module's job. The module
never learns "where a signal came from", because it is never told.

---

## 12. Integration with the engine

`Perceived.symbol` is the `Observation` fed to active inference. Nothing else
changes:

- The engine sees a stream of discovered symbol ids.
- Memory stores the id as the observation; the raw bytes are recoverable through
  `signal_of` for human-readable logs.
- Affect is not touched by this module.

No word is formed here. When recurring *sequences* of symbols are later discovered
by prediction, that is a separate stage with its own spec.

---

## 13. Metrics and acceptance gates

The experimenter knows the text. **The system's inventory is still discovered,
not configured** — the expected set is computed from the stream and never passed
in.

| Gate | Measurement | Pass |
|---|---|---|
| G-1 identity | Every occurrence of a signal over a long stream | Exactly one symbol |
| G-2 discovery | Inventory after exposure | Equals the set of distinct signals seen; no extra, no missing |
| G-3 novelty | A signal never seen in exposure | New symbol, `novel == true`, no error |
| G-4 stability | Save, reload, continue | Mapping identical |
| G-5 no-help audit | Static inspection + type shape | No table, no decode, no folding; `Signal` has exactly one field |
| G-6 order | Permuted exposure order | Same signal↔symbol bijection, ids may differ |
| G-7 no special cases | Source audit | No branch on specific byte values anywhere in the module |
| G-8 modality-agnostic | Source audit | No text, character, or channel reference in the module |

### 13.1 Required tests

- `roundtrip`: `to_bytes` → `from_bytes` preserves ids and signals exactly.
- `identity_is_total`: a long mixed stream never yields two symbols for one signal.
- `inventory_grows_by_one`: each new signal adds exactly one symbol.
- `space_is_not_special`: a stream including space allocates it like any other
  signal; the source contains no `b" "` comparison.
- `multibyte_is_one_signal`: `[0xC3,0xA9]` is a single symbol, distinct from
  `[0xC3]` and from `[0xA9]`.
- `empty_signal_is_a_symbol`: the empty vector is discovered, counted, and
  round-trips with `len = 0`.
- `no_canonical_equivalence`: `[0xC3,0xA9]` and `[0x65,0xCC,0x81]` are different
  symbols.
- `order_free`: two shuffled runs agree on the bijection.
- `capacity_is_declared`: exhausting the id space returns an error, never recycles.
- `no_alphabet_in_source`: a source audit test greps the module for forbidden
  constants, tables, and byte literals.
- `signal_has_no_type`: compile-time assertion that `Signal` has exactly one field.

---

## 14. Exposure protocol

- **Stream.** Signals arrive in a deterministic seeded order from a text channel.
- **Framing.** One signal per Unicode scalar value, as its UTF-8 bytes (§18.1).
  The channel finds the boundaries; this module never segments.
- **No labels.** The evaluator computes the expected inventory from the same stream
  and never passes it in.
- **Long tail.** The corpus should include rare signals (digits, punctuation, an
  accented letter) so novelty is exercised, not assumed.

---

## 15. Failure modes and honest limits

| Failure | Cause | Status |
|---|---|---|
| `A` and `a` are different symbols | Case folding is forbidden here | Expected; equivalence is a later stage |
| `é` (precomposed) and `é` (decomposed) are different | No canonical normalization | Correct: no help |
| Homoglyphs are distinct | No confusable table | Correct: no help |
| Word boundaries unknown | No segmentation | Deferred, by design |
| Inventory exhaustion | More than 65,536 distinct signals | Declared error, stream stops |
| Cross-channel merge | Identical bytes from two channels | Honest; separation is the channel's job |

> **Law of this module:** the system's alphabet is exactly the set of signals it
> has met. Nothing more, nothing less.

---

## 16. What this is not

- Not a tokenizer. There is no vocabulary to tokenize into.
- Not a decoder. Bytes are never turned into characters.
- Not normalization. No signal is rewritten.
- Not language. A symbol is a handle with no meaning.
- Not segmentation. One sample, one signal.
- Not semantics. No symbol is assigned value here.
- Not case-insensitive, not accent-insensitive, not whitespace-aware.

---

## 17. Implementation status

Landed as a standalone, dependency-free workspace crate (PR #3, merged
2026-12-09 as `0d5657c`):

| Path | Contents |
|---|---|
| `Perception/Text/src/signal.rs` | `Signal`, sample-size validation |
| `Perception/Text/src/inventory.rs` | symbol allocation, mapping, capacity |
| `Perception/Text/src/codec.rs` | `SYM1` encode/decode, atomic `save` / `load` |
| `Perception/Text/src/lib.rs` | `TextPerception`, `Perceived`, `TextError` |
| `Perception/Text/tests/text_perception.rs` | gates G-1 … G-8 and the required tests |
| `Perception/Text/README.md` | store contract, bounds, clock policy |

The crate is a workspace member and is **not wired into `SoulModel`**. The
`symbols` manifest entry remains conditional on that wiring.

No changes to `active_inference`, `Emotion`, or `memory` were required.

Verified in CI: `text-perception` job green (format, strict Clippy, 13 tests),
whole-repository `verify` job green. No local build or test was run on the slow
machine.

---

## 18. Decisions

### 18.1 Resolved

| Decision | Resolution | Date |
|---|---|---|
| Text channel framing | **One signal per character's UTF-8 bytes.** A character is never split; `é` is one signal, not two. The channel emits a signal only for a complete, valid scalar. | 2026-12-08 |
| Empty signal | **Accepted.** Surface and format are `0..=64` bytes. This resolves the draft conflict between "any byte vector is valid" (§5.5) and the old `1..=64` format range; §9.2 was corrected. | 2026-12-09 |
| Implementation location | **Standalone crate at `Perception/Text/`**, a workspace member, not wired into `SoulModel`. | 2026-12-09 |

Consequences of the resolved framing, restated so they cannot drift:

- The text channel decodes UTF-8 **at its boundary** to find character boundaries.
  That decode is framing, not identity: the module still receives opaque bytes and
  never sees a `char`.
- Valid UTF-8 is a precondition of the channel. Invalid bytes are rejected before
  `TextPerception`, never repaired or replaced.
- Framing is per **Unicode scalar value**, not per grapheme cluster. A base letter
  plus a combining mark arrives as two signals. That is a declared limitation
  (§15), not a bug.
- Changing this framing later is a channel-contract change, not a change to this
  module.

### 18.2 Open

1. **Larger sample bound for other channels.** 64 bytes is fixed for now; audio or
   image channels may need more, which would be a declared format change.
2. **Where ids enter memory.** As the `observation` field directly (proposed), or
   wrapped in a prefix to keep channels distinguishable.
3. **Capacity policy.** Implemented as 65,536 with a declared error. A larger id
   space (`u32`) would be a format change.
4. **Corpus.** Which text the first exposure uses — prose, a word list, or a
   synthetic stream.
5. **Log rendering.** Whether the diary prints `symbol 12` or resolves it back to
   bytes for readability.
