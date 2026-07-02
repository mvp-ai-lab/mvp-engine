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

## Catalog Test

Enable `tests/smoke/hooks/auxiliary_hidden_layout.py` when auxiliary tensors are
available only at runtime. Copy it into the recipe-local `smoke/` assertion
directory and fill `AUXILIARY_HIDDEN_EXTRACTOR` so the smoke wrapper can collect
`inputs_embeds` and auxiliary tensors from the real forward call.

## Validation Targets

- LLM receives local `inputs_embeds` plus global auxiliary hidden tensors.
- Deepstack or router states still use global masks after token slicing.
- No shape error occurs, but parity fails because auxiliary rows are shifted.
