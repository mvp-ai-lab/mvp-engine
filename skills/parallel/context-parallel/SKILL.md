---
name: context-parallel
description: Add, review, update, and validate recipe-local context-parallel
  training using mvp-engine's context mesh, ParallelPlanProvider CP plans,
  Ulysses attention, CPKit sequence specs, model-family CP helpers,
  plan-owned CP/TP gradient SUM via grad_accumulation_scope, and the bundled
  context-parallel test catalog.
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
  setup, including this skill's config-driven smoke/parity runners.

## Required Inputs

Identify these before editing:

- target recipe, config, engine, and model patch files;
- target `parallel.mesh.context`;
- active `shard` and `tensor` mesh settings;
- top-level model class instantiated by training;
- attention runtime class names and Q/K/V layout (`BHSD` or `BSHD`);
- dense sequence fields and their split dimension;
- model-family fields such as image/video/audio rows and their split unit;
- how labels, `shift_labels`, `position_ids`, `metadata.attention_segment_ids`, and
  `cu_seq_lens*` are built;
- how dataloader distribution excludes context ranks and how a smoke hook can
  identify one logical sample before CP slicing;
- train path: `forward_step` → `loss_step` → `backward_step` inside
  `grad_accumulation_scope`; scope owns CP/TP SUM on window close; then
  optional AMP unscale, token/global `rescale_grads`, clip, step;
- available runtime validation resources and invocation-scoped model/data
  paths; never copy user, checkout, cache, dataset, or run-specific paths into
  recipe tests.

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
- copy every selected catalog Python file byte-for-byte. Copy
  `tests/recipe_config.py.template` once as
  `tests/skills/context-parallel/recipe_config.py` and put all recipe-specific
  globs, class names, extractors, probes, variants, and comparators there;
- ensure the recipe uses the repository `tests/test_structure.py` and
  `tests/test_contract.py` templates, plus this skill's
  `tests/test_smoke.py.template` when runtime proof is required and
  `tests/test_parity.py.template` when expected relationships across run
  variants are claimed;
- never edit a copied canonical assertion to fit a recipe. Catalog modules load
  uppercase settings from the single recipe-owned config;
- use `common.call_argument(args, kwargs, name, position=...)` in wrapped
  forward extractors so equivalent keyword and positional call styles are both
  handled;
- enable `contract/data_distribution.py` for distributed recipes and
  `contract/runtime_resources.py` whenever smoke or parity runners are
  installed;
- enable `smoke/hooks/data_distribution.py` for CP-on smoke and configure its
  `LOGICAL_SAMPLE_EXTRACTOR` from the raw pre-slice batch;
- enable `smoke/hooks/runtime_evidence.py` for every hard smoke used as
  correctness evidence;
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
  context_parallel:
    implementation: ulysses
    attn_implementation: flash_attention_2
```

Rules:

- `context > 1` activates the context mesh role; the resolved `ParallelMesh`
  drives CP activation, so `parallelize_model` builds a `CPPlan` only when the
  context dimension resolves to a size greater than one (YAML `-1` resolves
  against the runtime world size).
- `shard > 1` is required because pure model parallelism is rejected.
- Sequence TP placements on BHSD CP modules are rejected; prefer BSHD when
  composing CP with sequence TP.
- Context ranks must receive the same logical samples.
- Dataloader sharding and global batch accounting must exclude `context` and
  `tensor`.
- Recipe `prepare_model` must return the bound pair from
  `parallelize_model(model, mesh, config, provider)` as `(model, ParallelPlan)`.
- Plan config keys for the call are `data_parallel`, optional `tensor_parallel`,
  and `context_parallel` with `{implementation, attn_implementation}`. Map recipe
  YAML mesh and `context_parallel` into that plan config.
- CP parameter-gradient SUM is declared on `CPPlanSpec.parameter_grad_sums` and
  executed by `grad_accumulation_scope` → `reduce_cp_tp_parameter_grads`.

### 4. Bind Attention Via Plan Provider

Implement `ParallelPlanProvider.build_cp_plan_spec(model) -> CPPlanSpec`. Select
attention modules with `ModuleRuleSpec` / `ModuleSelector` and set layout with
`CPAction`:

```python
from mvp_engine.distributed.cp import CPAction, CPPlanSpec
from mvp_engine.distributed.core.rules import ModuleRuleSpec, ModuleSelector

def build_cp_plan_spec(self, model):
    return CPPlanSpec(
        rules=(
            ModuleRuleSpec(
                name="ulysses_attn",
                selector=ModuleSelector(module_type="<AttentionRuntimeClass>"),
                action=CPAction(qkv_layout="BHSD", implementation="ulysses"),
                expect="one_or_more",
            ),
        ),
        parameter_grad_sums=(...),  # exact ParameterGradSumAction paths
    )
```

`parallelize_model(..., provider)` builds and applies the plan: matching modules
get Ulysses via `AttentionInterface` (`ulysses_sp`). Prefer inspectable provider
rules in recipe code over ad-hoc model attributes. If the installed model wraps
or overrides attention dispatch, also validate the executable path with
`mechanisms/custom_attention_dispatch.md`. If its forward calls Transformers
`create_causal_mask`, register the same CP backend with `AttentionMaskInterface`;
attention registration alone may drop a local padding mask. Keep mask behavior
identical across context ranks, or prove a mask-free packed/varlen path.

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
    CPSequenceSpec("metadata.attention_segment_ids", dim=1, pad_value=0),
    CPSequenceSpec("metadata.token_source_ids", dim=1, pad_value=-1),
    CPSequenceSpec("metadata.loss_token_source_ids", dim=1, pad_value=-1),
    CPSequenceSpec("position_ids", dim=2, pad_value=0),
]

batch = self.cp_kit.pad_sequence_batch(batch, cp_sequence_specs)
batch = prepare_packed_model_inputs(...)
batch = self.cp_kit.slice_sequence_batch(batch, cp_sequence_specs)
```

Keep topology metadata global when the attention backend expects global packed
boundaries. Slice dense token/media tensors. For model-family fields whose valid
split unit is larger than one element, set `pad_scale` explicitly.

For merge-unit media encoders, keep global grid/boundary metadata replicated,
derive local raw-row indices from that metadata, and trim padded merged features
before global placeholder matching. The context-group union must reconstruct
the original raw rows and merged features exactly once.
For `QwenVLCPKit.local_visual_patch_indices(...)`, clamped padding indices are
execution padding rather than valid ownership. Track valid/padded rows
separately. With equal-size collectives, gather padded feature chunks plus
validity/ordinal metadata first, then trim/filter globally before placeholder
matching; local pre-gather trimming is valid only with an explicit varlen
collective. Prove ordered placeholder ordinals.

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

Auxiliary states may be dense `[B,S,H]` or sparse `[V,H]`. For sparse states,
carry the local token mask, a dense token-to-global-ordinal map using `-1`
outside the mask, and the sparse row ordinals. Require one ordered row per
masked token and exact map selection, then reconstruct ordinal/hash order across
context ranks in parity.

Use CPKit transforms deliberately:

- `gather_sequence(...)` for token-aligned global masks or placeholder matching;
- `gather_seq_scatter_hidden(...)` for full sequence/hidden-sharded merge work;
- `scatter_seq_gather_hidden(...)` before returning to local sequence/full
  hidden LLM execution.

### 7. CP Gradient SUM (Engine-Owned)

The base engine wraps forward+backward in
`grad_accumulation_scope(model, plan, micro_step, window_size=...)`. When the
accumulation window closes, the scope runs
`reduce_cp_tp_parameter_grads(model=model, plan=plan)` (CP SUM then TP sequence
SUM from the bound plan). Then `optimizer_step` clips and steps.

```python
# train_exec_step (base Engine; keep if overriding)
with grad_accumulation_scope(
    self.model, self.parallel_plan, ctx.micro_step, window_size=ctx.window_size
):
    self.forward_step(ctx)
    self.loss_step(ctx)  # token SUM: accumulate + set ctx.loss
    self.backward_step(ctx)  # base path: ctx.loss.backward()
if ctx.is_step_end:
    self.optimizer_step(ctx)  # reduce/rescale (token path), clip, step
```

Declare which parameters need CP SUM in `CPPlanSpec.parameter_grad_sums`. If a
recipe adds AMP unscale or token/global rescale, those belong after the scope
has closed the window (so CP/TP SUM already ran) and before clip/step: unscale
first when a recipe-owned scaler is present, then `rescale_grads`, then clip.
Token-normed loss requires plan `data_parallel.gradient_reduction == "sum"` on
the kit mesh. Each parameter should appear under at most one of the CP or TP SUM
schedules.

## Test Catalog

Use the repository's layered test system:

- structure: files, imports, config, registry, and basic CP entrypoints;
- contract: cheap CP invariants such as specs, helper dataflow, dataloader
  distribution, portable runtime resources, attention dispatch, and optimizer
  order;
- smoke: one small CP-on runtime path;
- parity/impact: real CP-off/CP-on runs that validate expected
  relationships. Loss, gradients, and ownership should be equivalent within
  tolerance; declared memory or throughput impact should move in the expected
  direction.

If user or repository instructions provide accelerator/distributed resources,
attempt hard smoke/parity validation. A blocked or not-run hard validation is
unresolved, not a correctness pass.

Keep runtime plumbing portable and bounded:

- set `dev_mode=true` and disable checkpoint export for validation while
  retaining the real data, forward, backward, CP sync, clip, and optimizer path;
- inject model, dataset, account, reservation, scratch, and output locations at
  invocation time through environment variables, pytest options, or config
  overrides. Do not commit absolute execution-context paths;
- create a unique, nonexistent shared evidence directory outside the recipe,
  create it immediately before the command, export its absolute path as
  `MVP_CP_RUNTIME_EVIDENCE_DIR`, and let
  `smoke/hooks/runtime_evidence.py` create each `rank_*.json` exclusively;
- let the canonical smoke runner instrument every installed smoke assertion.
  Only after `engine.train()` returns successfully, it creates
  `assertion_receipt_rank_*.json` exclusively beside the runtime evidence. Each
  receipt lists every installed assertion id, engine phase, passed outcome, and
  call count, and binds the matching `rank_*.json` by SHA-256. A missing,
  duplicate, failed, or unexecuted installed assertion prevents receipt
  creation;
- make a recipe-local parity runner read its output root from
  `MVP_CP_PARITY_OUTPUT_DIR`. Point the variable at a unique nonexistent shared
  directory for every invocation; the bundled runner creates it exclusively
  and never deletes or reuses results;
- choose a smoke sample that exercises padding and every required model-family
  path. Record the exact executed command, exit status, actual mesh, completed
  step, loss token count, loss, and non-empty CP gradient-sync stats;
- compare real CP-off and CP-on runs at equal data-parallel world size and
  effective batch. The canonical probe requires actual loss token counts, loss,
  and post-sync gradient norm; it enforces exact tokens, loss relative error at
  most 0.005, and gradient-norm relative error at most 0.02. A CP-on variant
  with actual context size 1 is not evidence;
- declare `PARITY_SEMANTIC_CHECKS` and make the recipe comparator consume the
  complete CP-off and CP-on rank tuples. It must return exactly those named
  checks mapped to literal `True` and reject the canonical missing-CP-rank plus
  every per-rank semantic-payload mutation counterexample; returning static,
  length-only, rank-0-only success, `None`, or an empty mapping fails;
- if the optimizer step does not call an inspectable module-global gradient
  clip function, provide `PARITY_GRADIENT_NORM_OBSERVER_INSTALLER` in
  `recipe_config.py` to record the real post-sync norm from that engine.

After hard validation, preserve evidence under the caller's artifact root,
rerun structure and contract tests, and inspect ignored as well as tracked
recipe files. `contract/runtime_resources.py` must find no per-rank results
inside the recipe. Never remove an output that existed before the invocation.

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
- attention classes selected by `CPPlanSpec` / `CPAction` rules;
- fields covered by `CPSequenceSpec`;
- model-family patch location and matched mechanism files;
- that `grad_accumulation_scope` / `reduce_cp_tp_parameter_grads` run on window close;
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
- `tests/contract/data_distribution.py`: mesh-derived dataloader distribution.
- `tests/contract/runtime_resources.py`: portable smoke/parity resources and
  clean recipe-local results.
- `tests/contract/*.py`: cheap semantic CP invariants.
- `tests/recipe_config.py.template`: the only recipe-owned catalog settings
  surface; copied catalog modules remain byte-identical.
- `tests/test_smoke.py.template`: config-driven CP-on runner.
- `tests/test_parity.py.template`: exclusive external-output CP-off/on runner.
- `tests/smoke/hooks/data_distribution.py`: context-group logical sample
  replication before CP slicing.
- `tests/smoke/hooks/runtime_evidence.py`: invocation-scoped actual mesh/step
  evidence; the canonical smoke runner adds a hash-bound assertion receipt only
  after the complete train lifecycle returns.
- `tests/smoke/hooks/*.py`: runtime phase assertions loaded by smoke tests.
- `tests/test_smoke.py.template`: CP-on one-step runtime path.
- `tests/test_parity.py.template`: run-based parity runner.
- `tests/parity/parity_probe.py`: hard CP-off/CP-on expected-relationship
  validation.
