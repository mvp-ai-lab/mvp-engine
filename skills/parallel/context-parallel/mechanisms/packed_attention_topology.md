# Packed Attention Topology

Use when the recipe builds packed or varlen attention metadata such as
`metadata.attention_segment_ids`, `cu_seq_lens*`, `max_seqlen*`, or model-family equivalents.

This file owns the contract between attention topology metadata and the Q/K/V
tensors consumed by attention. It does not own mesh setup, generic CPKit
slicing, model-family field ownership, or parity artifact format.

## Invariant

- Dense token tensors may be context-local.
- Topology metadata must describe the Q/K/V layout that the attention call
  actually consumes.
- Padding is either isolated in topology or proven absent from Q/K/V.
- Local metadata and post-Ulysses gathered metadata must not be mixed.

## Test Catalog

- Contract tests must assert that `cu_seq_lens*[-1]` matches the flattened Q/K/V
  length for the attention path being checked.
- If a wrapper gathers Q/K/V before attention, validate the post-gather length,
  not only the pre-gather local length.
- If the only observable point is pre-Ulysses local Q/K/V, validate the global
  length as `local_qkv_length * context_size`; do not compare global
  `cu_seq_lens*[-1]` to the bare local length.
- If the cheap contract layer cannot observe Q/K/V tensors without running the
  model, put this check in a smoke hook or parity runner. Do not replace it with
  source-marker strings.
- When a cheap runtime probe can access Q/K/V shape and metadata in the same
  call, prefer that probe over source-only checks.

## Catalog Test

Enable `tests/smoke/hooks/packed_topology.py` when only runtime attention calls
can expose Q/K/V length. Copy it into the recipe-local `smoke/` assertion
directory and keep it byte-identical. In the sibling recipe-owned
`recipe_config.py`, set `PACKED_TOPOLOGY_CLASS_NAMES` and provide a
`PACKED_TOPOLOGY_EXTRACTOR` that returns `cu_seqlens` and `qkv_length` from the
real attention call. For a pre-Ulysses boundary, return `local_qkv_length` and
`context_size`; the canonical hook applies the global-topology assertion after
the extractor returns. Do not call canonical assertions from recipe config.
Resolve wrapped arguments with `common.call_argument(...)`; do not assume
`hidden_states` or topology metadata is always positional.

## Validation Targets

- CP-on loss differs while token slices reconstruct correctly.
- FlashAttention errors mention varlen length or cumulative sequence mismatch.
- The recipe passes catalog structure tests but reviewer finds local
  `cu_seq_lens` sent into gathered attention.
