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
- `contract/sequence_specs.py`: `CPSequenceSpec` covers token fields and safe
  padding.
- `contract/gradient_sync_order.py`: `sync_cp_grads(...)` order in optimizer
  steps.

## Enable Conditionally

- `contract/model_family_ownership.py`: recipe slices or forwards image, video,
  audio, media, retrieval, router, or other dense model-family fields.
- `contract/attention_dispatch.py`: model has custom, wrapped, dynamic, vision,
  audio, retrieval, or external attention dispatch.
- `smoke/hooks/attention_dispatch.py`: phase assertions that wrap configured
  attention forwards and prove they execute at runtime.
- `smoke/hooks/auxiliary_hidden_layout.py`: phase assertions that wrap
  `model.forward` and verify LLM-bound auxiliary tensor layout.
- `smoke/hooks/gradient_sync.py`: phase assertion for runtime CP grad-sync
  attachment.
- `smoke/hooks/model_family_ownership.py`: phase assertions that wrap
  `model.forward` and observe model-family field ownership.
- `smoke/hooks/packed_topology.py`: phase assertions that wrap configured
  attention forwards and verify runtime packed topology.
- repository `tests/templates/test_smoke.py.template`: correctness depends on a
  real CP-on runtime path, or resource instructions are available.
- `parity/parity_probe.py`: task claims CP-off/CP-on expected
  relationships, such as equivalent loss/gradients/ownership or directional
  memory/throughput impact.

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

Smoke:
- Copy selected `smoke/hooks/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/smoke/`.
- The repository smoke runner loads those modules and calls their
  `assert_<phase>_start/end` functions.
- Use `tests/templates/test_smoke.py.template` for CP-on smoke, then configure
  `WORLD_SIZE`, `CONFIG_OVERRIDES`, smoke module settings, and recipe-local
  extractor/probe functions.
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
- In `smoke/hooks/packed_topology.py`, an extractor may return either
  `qkv_length` for a post-gather attention boundary, or `local_qkv_length` plus
  `context_size` for a pre-Ulysses local-QKV boundary with global cu-seqlens.

Parity:
- Copy selected `parity/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/parity/`.
- The repository parity runner loads those modules, calls
  `parity_variants(ctx)`, runs each variant through the real recipe flow, writes
  per-rank results under a shared output directory, then calls
  `assert_expected(ctx)` on each configured `ParityProbe`.
- Fill variant configs plus probe `inject(...)`, `collect(...)`, and
  `assert_expected(...)` logic so the copied parity files encode the expected
  relationships.

Visibility:
- Keep selected tests visible to the coder.
- Do not replace selected tests with hidden checks.

## Missing Catalog Coverage

If an applicable CP invariant has no catalog test, the selected test set is
incomplete. Record the missing invariant and add a reusable catalog test before
claiming full CP coverage. Add a recipe-local temporary check only when the user
explicitly asks for one.
