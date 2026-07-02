---
name: context-parallel
description: Add, review, update, and validate recipe-local context-parallel
  training using mvp-engine's context mesh, Ulysses attention, CPKit sequence
  specs, model-family CP helpers, explicit CP gradient synchronization, and the
  bundled context-parallel test catalog.
---

# Context Parallel

## Goal

Add context parallelism to a recipe while preserving the non-CP training
semantics.

A correct CP implementation must:

- keep each context rank on the same logical samples;
- split dense token and model-family fields only with explicit ownership;
- route attention through CP-compatible runtime metadata or dispatch;
- preserve label, position, packing, auxiliary hidden, and gradient semantics;
- install and pass the applicable tests from this skill's test catalog before
  claiming correctness.

Use this skill as the workflow entry point. Read `runtime/contract.md` for
stable CP runtime facts. Then let the test-generator read `tests/index.md`,
select the applicable test catalog files, and install those tests into the
target recipe before coding starts. Do not add one mechanism file per model;
encode model-specific details in recipe-local code or recipe-local test knobs.

## File Roles

- `SKILL.md`: workflow, routing, and output expectations only.
- `runtime/contract.md`: stable CP runtime and kit contracts that
  apply before any model-family pattern.
- `mechanisms/*.md`: optional mechanism contracts; read only when that
  mechanism appears in the recipe.
- `tests/index.md`: test catalog routing for test-generator.
- `tests/**/*.py`: executable tests/assertions with metadata and guidance in
  module/function docstrings.
- `tests/**/*.py.template`: recipe-local scaffolds such as contract pipeline
  setup. Use repository smoke/parity templates for those runners.

## Required Inputs

Identify these before editing:

- target recipe, config, engine, and model patch files;
- target `parallel.mesh.context`;
- active `shard` and `tensor` mesh settings;
- top-level model class instantiated by training;
- attention runtime class names and Q/K/V layout (`BHSD` or `BSHD`);
- dense sequence fields and their split dimension;
- model-family fields such as image/video/audio rows and their split unit;
- how labels, `shift_labels`, `position_ids`, `pack_segment_ids`, and
  `cu_seq_lens*` are built;
- optimizer-step order: unscale, token/global rescale, CP sync, clip, step;
- available runtime validation resources.

Ask only when the target model, CP size, or validation hardware cannot be
derived from the repository or user request.

## Workflow

### 1. Install Tests First

Before large code edits, create the recipe-local test surface:

- read `tests/index.md`;
- select every applicable test file from `tests/structure`, `tests/contract`,
  `tests/smoke`, and `tests/parity`;
- copy selected structure files into
  `recipes/<recipe>/tests/skills/context-parallel/structure/`;
- copy selected `tests/contract/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/contract/`; the contract
  runner loads those modules and runs their module-defined `assert_*` functions;
- copy `tests/common.py` when selected contract modules import it;
- copy selected `tests/smoke/hooks/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/smoke/`; the smoke runner
  loads these modules and calls their `assert_<phase>_start/end` functions;
- copy selected `tests/parity/*.py` files into
  `recipes/<recipe>/tests/skills/context-parallel/parity/`; the parity runner
  loads these modules, calls `parity_variants(ctx)`, runs each variant through
  the real recipe flow, then calls `assert_expected(ctx)` on each configured
  `ParityProbe` to compare collected evidence;
- ensure the recipe uses the repository `tests/test_structure.py` and
  `tests/test_contract.py` templates, plus
  `tests/templates/test_smoke.py.template` when runtime proof is required and
  `tests/templates/test_parity.py.template` when expected relationships across
  run variants are claimed;
- fill documented recipe-local knobs, such as attention class names, field
  names, globs, runtime probes, smoke overrides, parity variant configs,
  evidence collectors, and relationship comparators;
- run the selected tests on the baseline and confirm they fail for missing CP
  behavior unless the test only checks catalog installation.

Tests must check invariants, not expected diffs from a demo. Do not delete,
weaken, skip, or satisfy tests with comments, marker strings, unused helpers, or
synthetic evidence.

### 2. Route Supplemental Files

Read these default files for every CP task:

- stable runtime and kit contracts:
  `runtime/contract.md`;
- test catalog routing:
  `tests/index.md`.

Then read only the mechanism files that match the recipe:

- packed or varlen attention metadata:
  `mechanisms/packed_attention_topology.md`;
- VLM, audio, retrieval, or other model-family dense fields:
  `mechanisms/model_family_field_ownership.md`;
- custom attention wrappers or external attention dispatch:
  `mechanisms/custom_attention_dispatch.md`;
- auxiliary hidden tensors entering the LLM:
  `mechanisms/auxiliary_hidden_layout.md`;
- custom optimizer step, gradient scaling, or clipping:
  `mechanisms/gradient_sync_order.md`;
- real distributed correctness or impact claim:
  `tests/parity/parity_probe.py`;

If a detail applies only to one recipe, keep it in that recipe. If it applies to
a model family, encode it as a conditional pattern or recipe-local assertion
knob. Promote only cross-recipe CP invariants to this file or the bundled test
catalog.

### 3. Configure Mesh And Backend

Use a context mesh dimension plus FSDP2 shard dimension:

```yaml
parallel:
  mesh:
    shard: <fsdp2 shard size>
    context: <cp size>
    tensor: <tp size>
  backend_kwargs:
    cp:
      implementation: ulysses
      attn_implementation: flash_attention_2
      grad_sync: true
      grad_reduce_dtype: float32
```

Rules:

- `context > 1` activates CP.
- `shard > 1` is required because pure model parallelism is rejected.
- `tp.builtin_sequence_parallel=true` is not compatible with active CP.
- Context ranks must receive the same logical samples.
- Dataloader sharding and global batch accounting must exclude `context` and
  `tensor`.
- For BF16/FP16 training, prefer `cp.grad_reduce_dtype: float32`.

### 4. Bind Attention Metadata

Bind CP metadata on the top-level model class that training instantiates:

```python
class <TopModelClass>(...):
    CP_MODULE_CONFIG = {
        "<AttentionRuntimeClass>": {"qkv_layout": "BHSD"},
    }
```

`parallelize_model(...)` reads this metadata when CP is active and routes
matching attention modules through Ulysses. Class-level metadata is preferred,
but recipe-local patchers may also bind `model.CP_MODULE_CONFIG` dynamically
before `parallelize_model(...)`; installed tests should recognize either pattern.
If the installed model wraps or overrides attention dispatch, also validate the
executable dispatch path with `mechanisms/custom_attention_dispatch.md`.

### 5. Prepare Context-Local Batches

In recipe `train_pre_step`:

1. Build one explicit `CPSequenceSpec` list for dense token and model-family
   fields.
2. Pad global dense fields.
3. Build global packed metadata such as `position_ids` and `cu_seq_lens*`.
4. Slice dense fields to the local context rank.

Example:

```python
cp_sequence_specs = [
    CPSequenceSpec("input_ids", dim=1, pad_value=pad_token_id),
    CPSequenceSpec("attention_mask", dim=1, pad_value=0),
    CPSequenceSpec("labels", dim=1, pad_value=-100),
    CPSequenceSpec("shift_labels", dim=1, pad_value=-100),
    CPSequenceSpec("pack_segment_ids", dim=1, pad_value=0),
    CPSequenceSpec("position_ids", dim=2, pad_value=0),
]

batch = self.cp_kit.pad_sequence_batch(batch, cp_sequence_specs)
batch = prepare_packed_model_inputs(...)
batch = self.cp_kit.slice_sequence_batch(batch, cp_sequence_specs)
```

Keep topology metadata global when the attention backend expects global packed
boundaries. Slice dense token/media tensors. For model-family fields whose valid
split unit is larger than one element, set `pad_scale` explicitly.

### 6. Patch Model-Family Forward Logic

Use `CPKit` for generic sequence operations. Add a model-family helper only when
the model needs reusable local-index or media metadata logic.

The model patch contract:

- it receives already-local token and model-family tensors from
  `train_pre_step`;
- it does not silently rerun global slicing inside model forward;
- local media fields are consumed by the media encoder or documented as
  native-local;
- temporary full-sequence views are used only where placeholder/media merge
  needs them;
- the LLM enters with local sequence/full hidden layout and matching auxiliary
  tensors.

Use CPKit transforms deliberately:

- `gather_sequence(...)` for token-aligned global masks or placeholder matching;
- `gather_seq_scatter_hidden(...)` for full sequence/hidden-sharded merge work;
- `scatter_seq_gather_hidden(...)` before returning to local sequence/full
  hidden LLM execution.

### 7. Sync CP Gradients

At synchronized optimizer steps:

```python
stats = self.token_loss_kit.reduce_window()
self.scaler.unscale_(self.optimizer)
self.token_loss_kit.rescale_grads(self.model.parameters(), stats)
if self.parallel_mesh.cp.active:
    sync_cp_grads(self.model)
clip_grad_norm_(self.model, max_grad_norm)
```

Order matters: unscale, token/global gradient rescale, CP gradient sync, clip,
optimizer step. Keep CP sync in recipe engines that actually run CP, not shared
base engines.

## Test Catalog

Use the repository's layered test system:

- structure: files, imports, config, registry, and basic CP entrypoints;
- contract: cheap CP invariants such as specs, helper dataflow, bound patches,
  attention dispatch, and optimizer order;
- smoke: one small CP-on runtime path;
- parity/impact: real CP-off/CP-on runs that validate expected
  relationships. Loss, gradients, and ownership should be equivalent within
  tolerance; declared memory or throughput impact should move in the expected
  direction.

If user or repository instructions provide accelerator/distributed resources,
attempt hard smoke/parity validation. A blocked or not-run hard validation is
unresolved, not a correctness pass.

Generate parity evidence non-invasively by default: use recipe-local runners,
smoke hooks, method wrappers, or generic observation surfaces before changing
production recipe engine/model code. The parity runner writes per-rank results
under its configured output directory so spawned workers and the pytest parent
compare the same files on shared storage. Evidence may be any JSON-serializable
object: numbers, text, token lists, topology dictionaries, event traces, file
manifests, or nested combinations of those. The selected parity assertion
interprets that evidence.

Use `tests/index.md` to map recipe mechanisms to catalog tests. Each selected
test file carries its own metadata and usage guidance in docstrings. Do not
force parity evidence into structure or contract tests; collect and compare it
only in parity/impact tests.

## Output

Report:

- files changed;
- CP size and mesh config;
- attention classes covered by `CP_MODULE_CONFIG`;
- fields covered by `CPSequenceSpec`;
- model-family patch location and matched mechanism files;
- where `sync_cp_grads(...)` runs;
- installed tests and results;
- smoke/parity commands, collected evidence, and results;
- unresolved blocked runtime validation, if any.

## File Map

Default:

- `runtime/contract.md`: stable CP runtime and kit contracts.
- `tests/index.md`: test catalog routing.

Conditional:

- `mechanisms/packed_attention_topology.md`: packed/varlen metadata.
- `mechanisms/model_family_field_ownership.md`: non-token dense fields.
- `mechanisms/custom_attention_dispatch.md`: wrapped or external attention.
- `mechanisms/auxiliary_hidden_layout.md`: auxiliary hidden tensors entering the
  LLM.
- `mechanisms/gradient_sync_order.md`: custom optimizer or grad scaling.
- `tests/structure/file.py`: CP-relevant recipe file surfaces.
- `tests/structure/config.py`: CP config fields are present and inspectable.
- `tests/structure/engine.py`: CP engine hook points are present.
- `tests/contract/cp_config.py`: mesh/backend config contract.
- `tests/contract/*.py`: cheap semantic CP invariants.
- `tests/smoke/hooks/*.py`: runtime phase assertions loaded by smoke tests.
- repository `tests/templates/test_smoke.py.template`: CP-on one-step runtime
  path.
- repository `tests/templates/test_parity.py.template`: run-based parity
  runner.
- `tests/parity/parity_probe.py`: hard CP-off/CP-on expected-relationship
  validation.
