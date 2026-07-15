# Auxiliary Hidden Layout

Use when visual deepstack tensors, router hidden states, cached embeddings, or
other auxiliary hidden tensors enter the LLM next to `inputs_embeds`.

This file owns layout agreement for auxiliary hidden tensors at the LLM
boundary. It does not own media encoder ownership, attention dispatch, or
CP-off/CP-on parity evidence.

## Invariant

- Tensors entering the LLM must share the same sequence ownership as
  `inputs_embeds`.
- If `inputs_embeds` is local sequence/full hidden, auxiliary hidden states must
  be local sequence/full hidden too.
- Sequence/full-hidden transforms must bracket the operation that needs that
  layout and then return to the LLM layout.

## Test Catalog

- Contract tests should require local masks or indices to be used when selecting
  auxiliary hidden states.
- `scatter_seq_gather_hidden(...)` alone is not proof that an auxiliary tensor
  was selected back to local token positions.
- If the contract layer cannot access tensors without running the model,
  put `assert_auxiliary_hidden_layout(...)` in a smoke hook or parity runner.
  Do not replace tensor-shape proof with marker strings.
- A cheap runtime hook can compare auxiliary sequence length against
  `inputs_embeds.shape[1]`.
- Some models expose sparse auxiliary rows such as DeepStack `[V,H]` instead
  of dense `[B,S,H]`. Represent each sparse observation as
  `{"tensor": value, "token_mask": local_mask, "token_ordinal_map": map,
  "token_ordinals": ordinals}`. Use `-1` outside the mask and require
  `map[local_mask] == ordinals`; this binds sparse rows to actual local token
  positions instead of accepting an unrelated increasing list.
  The canonical smoke hook verifies one row per local masked token and strictly
  ordered global ordinals. Parity must additionally reconstruct the complete
  ordinal set across context ranks and compare ordered row hashes with the
  producer output; shape/count evidence alone is insufficient.

## Catalog Test

Enable `tests/smoke/hooks/auxiliary_hidden_layout.py` when auxiliary tensors are
available only at runtime. Copy it into the recipe-local `smoke/` assertion
directory and keep it byte-identical. Set `AUXILIARY_HIDDEN_EXTRACTOR` in the
sibling recipe-owned `recipe_config.py` so the smoke wrapper can collect
`inputs_embeds` and auxiliary tensors from the real forward call. When the
top-level model does not receive that boundary, set
`AUXILIARY_HIDDEN_TARGET_GETTER` to return the inner LLM module. Extractors must
use `common.call_argument(...)` for arguments that callers may pass either by
keyword or position.

## Validation Targets

- LLM receives local `inputs_embeds` plus global auxiliary hidden tensors.
- Deepstack or router states still use global masks after token slicing.
- No shape error occurs, but parity fails because auxiliary rows are shifted.
