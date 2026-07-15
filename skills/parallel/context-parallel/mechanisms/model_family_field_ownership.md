# Model-Family Field Ownership

Use when forward-consumed fields are not plain token tensors: images, videos,
audio, dense retrieval chunks, router inputs, or other model-family rows.

This file owns dense model-family field ownership and model-side consumption. It
does not own generic CPKit semantics, attention topology metadata, or parity
artifact format.

## Invariant

- Every dense field consumed by forward has a declared owner layout.
- Fields sliced in `train_pre_step` must be consumed as local fields by the
  model patch.
- Replicated model-family fields are allowed only when explicitly documented and
  validated for memory/correctness impact.
- Split units must respect model-family boundaries such as merge groups,
  tubelets, frames, or audio windows.

## Test Catalog

- Contract tests must derive model-family fields from `CPSequenceSpec` and
  require matching model-side dataflow.
- Helper outputs such as local indices, local dense rows, or gathered/scattered
  features must feed media encoder, placeholder merge, attention, or LLM input
  paths.
- Marker strings, unused helper calls, debug assignments, and immediate inverse
  gather/scatter round trips do not count.

## Catalog Test

Enable `tests/contract/model_family_ownership.py`. Set
`MODEL_FAMILY_SEQUENCE_FIELDS` in the sibling recipe-owned `recipe_config.py` when field names are not
inferable from `CPSequenceSpec`. Use `MODEL_FAMILY_NATIVE_LOCAL_FORWARD=True`
only when a runtime validation proves the installed forward natively consumes
CP-local fields. Enable `tests/smoke/hooks/model_family_ownership.py` or
declared parity/impact artifacts for that proof. The contract helpers
`assert_model_family_dataflow_contract(...)` and
`assert_cp_helper_outputs_drive_dataflow(...)` enforce cheap source-level
ownership checks.

## Validation Targets

- The context-group union of local model-family rows reconstructs the original
  rows exactly once, without gaps or duplicates.
- Global grids, boundaries, and media order stay replicated when local
  encoders need them to derive positions or varlen topology.
- Padding respects the field's declared merge, tubelet, frame, window, chunk,
  or routing unit.
- `QwenVLCPKit.local_visual_patch_indices(...)` pads by clamping extra indices
  to the final real raw row. Those returned indices are execution inputs, not a
  padding-validity mask and not proof of exact-once ownership. Derive real and
  padded raw-row counts separately, mark padding explicitly, and exclude it
  when reconstructing valid-row ownership.
- Equal-size collectives must gather each rank's padded feature chunk together
  with validity/ordinal metadata first. Filter or trim the reconstructed global
  feature rows only after that gather and before placeholder matching. Do not
  locally trim to unequal lengths unless the recipe uses an explicit varlen
  gather.
- For merge-unit placeholder models, trim padded merged features before
  placeholder matching. When matching needs global token/media order, gather
  local merged features, match in global order, then return `inputs_embeds` to
  the LLM's local-sequence layout. Return auxiliary hidden tensors to that same
  layout only when the model produces or consumes them.
- Runtime evidence records raw-row, merged-feature, and placeholder-token
  ownership separately at every ownership-changing stage used by the recipe;
  equal tensor shapes alone do not prove those mappings agree.
- Parity evidence must distinguish valid raw rows from clamped padding, trim
  padded merged features, and prove ordered placeholder/auxiliary ordinals.
