# Context Parallel Test Catalog

Use this file to select tests before coding. Read candidate Python module
docstrings for exact activation metadata, resources, install target, failure
meaning, and anti-gaming rules.

## Always Consider

- `structure/file.py`: recipe has CP-relevant config, engine, model, and test
  surfaces.
- `structure/config.py`: parsed config exposes CP mesh/backend fields.
- `structure/engine.py`: engine exposes CP wiring hook points.
- `contract/cp_config.py`: mesh/backend config can activate CP safely.
- `contract/data_distribution.py`: dataloader sharding derives from the full
  parallel mesh so context ranks are not treated as data-parallel ranks.
- `contract/sequence_specs.py`: `CPSequenceSpec` covers token fields and safe
  padding.
- `contract/gradient_sync_order.py`: `grad_accumulation_scope` /
  `reduce_cp_tp_parameter_grads` relative to clip/optimizer step.

## Enable Conditionally

- `contract/model_family_ownership.py`: recipe slices or forwards image, video,
  audio, media, retrieval, router, or other dense model-family fields.
- `contract/attention_dispatch.py`: model has custom, wrapped, dynamic, vision,
  audio, retrieval, or external attention dispatch. Set
  `CP_ATTENTION_MASK_BACKEND` for dense Transformers paths that call
  `create_causal_mask`, and bind `CP_ATTENTION_MASK_INSTALLER` to the production
  registration function; leave both unset only for a proven mask-free packed path.
- `smoke/hooks/attention_dispatch.py`: phase assertions that wrap configured
  attention forwards and prove they execute at runtime.
- `smoke/hooks/data_distribution.py`: pre-slice logical sample identity is
  equal and non-empty across each active context group.
- `smoke/hooks/auxiliary_hidden_layout.py`: phase assertions that wrap
  `model.forward` and verify LLM-bound auxiliary tensor layout.
- `smoke/hooks/gradient_sync.py`: phase assertion for runtime CP parameter-grad
  SUM execution via `reduce_cp_tp_parameter_grads`.
- `smoke/hooks/model_family_ownership.py`: phase assertions that wrap
  `model.forward` and observe model-family field ownership.
- `smoke/hooks/packed_topology.py`: phase assertions that wrap configured
  attention forwards and verify runtime packed topology.
- `smoke/hooks/runtime_evidence.py`: a hard smoke used as correctness evidence
  records the actual mesh, completed step, recipe metrics, and CP sync stats in
  an invocation-scoped external directory. The canonical runner separately
  records which installed assertions actually passed after training returns.
- `test_smoke.py.template`: correctness depends on a real CP-on runtime path,
  or resource instructions are available.
- `parity/parity_probe.py`: task claims CP-off/CP-on expected
  relationships, such as equivalent loss/gradients/ownership or directional
  memory/throughput impact.
- `contract/runtime_resources.py`: smoke/parity runners are installed; resource
  and artifact paths must remain invocation-scoped and portable.

## Installation Rule

Install only the selected catalog files.

Structure:
- Copy selected `structure/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/structure/`.

Contract:
- Copy selected `contract/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/contract/`.
- The repository contract runner loads every module there and runs
  module-defined `assert_*` functions.
- Copy `common.py` to `recipes/<recipe>/tests/skills/context-parallel/common.py`
  when selected modules import it.

Configuration:
- Copy selected catalog Python files byte-for-byte. Do not put recipe settings
  or extractors in those copies.
- Copy `recipe_config.py.template` to
  `recipes/<recipe>/tests/skills/context-parallel/recipe_config.py` and fill the
  applicable uppercase settings there. Every canonical contract, smoke, and
  parity module loads that one config.
- Use `common.call_argument(...)` in forward extractors whenever an argument
  can be positional or keyword.

Smoke:
- Copy selected `smoke/hooks/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/smoke/`.
- The repository smoke runner loads those modules and calls their
  `assert_<phase>_start/end` functions.
- Copy `test_smoke.py.template` as the recipe's `tests/test_smoke.py`. Set
  `SMOKE_CONFIG_NAME`, `SMOKE_WORLD_SIZE`, `SMOKE_CONFIG_OVERRIDES`, and every
  extractor/probe only in `recipe_config.py`.
- Configure `LOGICAL_SAMPLE_EXTRACTOR` in `recipe_config.py` to return stable
  sample ids or a digestible view of the raw pre-slice batch. Rank ids,
  rank-local slices, and constants are not valid sample identities.
- Keep smoke overrides minimal but internally consistent. For a one-step smoke,
  set `optim.gradient_accumulation_steps=1` and set
  `optim.global_batch_size` to
  `data_parallel_world_size * data.batch_size * gradient_accumulation_steps`.
  Do not leave a production global batch size that turns smoke into a long
  accumulation run.
- In `smoke/hooks/model_family_ownership.py`, put only fields that must appear
  in the selected smoke sample in `MODEL_FAMILY_FIELDS`. Put valid-but-absent
  fields, such as a video tensor in an image-only smoke sample, in
  `OPTIONAL_MODEL_FAMILY_FIELDS`.
- When `local_visual_patch_indices(...)` introduces clamped padding, make the
  model-family probe report valid and padded rows separately. Do not count the
  clamped copies as reconstructed source ownership; trim their merged features
  before placeholder matching and prove placeholder ordinals in parity.
- For sparse auxiliary states such as `[V,H]` DeepStack rows, return
  `{"tensor", "token_mask", "token_ordinal_map", "token_ordinals"}` records from
  `AUXILIARY_HIDDEN_EXTRACTOR`. The smoke hook checks local one-to-one ordering;
  parity must compare the complete cross-rank ordinal sequence and row hashes.
- In `smoke/hooks/packed_topology.py`, an extractor may return either
  `qkv_length` for a post-gather attention boundary, or `local_qkv_length` plus
  `context_size` for a pre-Ulysses local-QKV boundary with global cu-seqlens.
- Set `dev_mode=true` and disable checkpoint export before the first full-model
  run without disabling forward, backward, optimizer, CP sync, clipping, or
  hooks.
- For hard smoke evidence, create a unique shared directory outside the recipe,
  export its absolute path as `MVP_CP_RUNTIME_EVIDENCE_DIR`, and configure
  `RUNTIME_EVIDENCE_REQUIRED_KEYS` for the claimed metrics. The hook writes
  files exclusively and rejects stale names.
- The canonical runner instruments every installed smoke assertion and requires
  each unique metadata id to execute successfully. After the complete train
  lifecycle returns, it exclusively writes
  `assertion_receipt_rank_<rank>.json`, listing each id, actual engine phase,
  passed outcome, and call count. The receipt binds `rank_<rank>.json` by
  SHA-256; recipe-specific extractors cannot populate or override it.
- Effective tokens, normalized loss, active context size, a completed optimizer
  step, and non-empty CP gradient-sync stats are mandatory canonical evidence;
  `RUNTIME_EVIDENCE_REQUIRED_KEYS` can only add recipe-specific fields.

Parity:
- Copy selected `parity/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/parity/`.
- The repository parity runner loads those modules, calls
  `parity_variants(ctx)`, runs each variant through the real recipe flow, writes
  per-rank results under a shared output directory, then calls
  `assert_expected(ctx)` on each configured `ParityProbe`.
- Copy `test_parity.py.template` as the recipe's `tests/test_parity.py`. Define
  variant settings, recipe observers, collectors, and comparators only in
  `recipe_config.py`.
- Keep the copied parity probe byte-identical. Put the injector, collector,
  comparator, variants, expected context size, and expected data-parallel world
  size in `recipe_config.py`.
- Make the recipe-owned parity runner read `MVP_CP_PARITY_OUTPUT_DIR` at
  invocation time. Pass a unique nonexistent shared directory; the bundled
  runner creates it exclusively, preserves per-rank JSON, and never reuses or
  deletes a pre-existing directory.
- The canonical probe independently rejects CP-off with context other than 1,
  CP-on with context 1, mismatched actual/configured world size, changed
  data-parallel world size, incomplete ranks, and runs with no completed step.
- It also records the actual micro batch and accumulation settings, rejects
  unequal effective global batch, collects loss/tokens/gradient norm from the
  executed optimizer path, and enforces exact tokens plus 0.005/0.02 relative
  loss/gradient tolerances.
- `PARITY_EVIDENCE_COLLECTOR` must return non-empty recipe evidence in addition
  to the canonical core metrics. Declare `PARITY_SEMANTIC_CHECKS`; the
  comparator must consume every payload in the all-rank CP-off/CP-on tuples,
  return exactly those named checks as literal `True`, and reject the canonical
  missing-CP-rank plus every per-rank semantic-payload mutation counterexample.
  Static, length-only, rank-0-only, or no-op comparators fail. Canonical core
  metrics are also checked across every rank, not only rank 0.
- The canonical observer locates the clip callable used by the actual
  `optimizer_step`. Configure `PARITY_GRADIENT_NORM_OBSERVER_INSTALLER` in
  `recipe_config.py` only when that callable is not inspectable.
- `contract/runtime_resources.py` rejects committed absolute runtime paths and
  leftover recipe-local `rank_*.json` results. Rerun it after hard validation
  and inspect ignored files too.

Visibility:
- Keep selected tests visible to the coder.
- Do not replace selected tests with hidden checks.

## Missing Catalog Coverage

If an applicable CP invariant has no catalog test, the selected test set is
incomplete. Record the missing invariant and add a reusable catalog test before
claiming full CP coverage. Add a recipe-local temporary check only when the user
explicitly asks for one.
