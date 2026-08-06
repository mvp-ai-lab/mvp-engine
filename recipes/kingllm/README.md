# Kingllm

`kingllm` is a text-only pretrain recipe forked from `qwen3` (Qwen3 backbone). It uses a recipe-local
`KingllmDataKit`, the generic `LLMModelKit`, and the shared `TokenNormedLossKit`, `OptimKit`, and `MFUKit`.

## What it does

- Reads plain text from a Lance source via `mvp_dataset` (one configurable text
  field, default `data`).
- Tokenizes each document, appends EOS, and splits overlong documents into
  `max_seq_len` chunks (no data dropped by truncation).
- Packs tokenized samples with the LLM Kit stream packer, concatenating tokens
  in order and slicing fixed-length training chunks.
- Trains with **full-token next-token loss** (`labels = input_ids`) on the
  packed stream. Sample-level attention/position isolation is available through
  config, but disabled by default.
- Uses token-normalized loss across gradient accumulation and data-parallel
  ranks (`TokenNormedLossKit`), FSDP2 wrapping with contiguous decoder-layer
  prefetch (`data_parallel.prefetch`), optional tensor parallel via
  `parallel.mesh.tensor > 1` (Qwen3 attention/MLP TP plan), gradient
  checkpointing, optional `torch.compile`, and MFU logging.
- Supports both random-initialized pretraining
  (`model.load_pretrained_model=false`, seeded by top-level `seed`) and
  continued pretraining from `Qwen/Qwen3-*-Base` weights
  (`load_pretrained_model=true`).

## Data

The Lance source should expose a text column (default `data`). Each row is one
raw document. Optional ID selection is configured with:

```yaml
data:
  sources:
    - name: train
      path: /data/train.lance
      id_field: "id"
      include_ids_file: ./data/include.txt
      exclude_ids_file: ./data/exclude.txt
```

ID files contain one string ID per non-empty line. KingLLM translates them into
bounded Lance `IN (...)` / `NOT IN (...)` predicates and delegates filtering,
cache, sharding, shuffle, and resume behavior to `mvp_dataset.Dataset.filter()`.
Duplicate file entries are removed, missing IDs are ignored, and results retain
Lance source order. Configuring both means “include first, then exclude.” A
complete Lance BTREE index on `id_field` is strongly recommended. Cache artifacts
use `MVP_DATASET_CACHE_DIR`; sparse include-filter performance is tracked by
`mvp-dataset` issue #21.

Multiple raw-row sources can be mixed before the shared tokenizer and packer:

```yaml
data:
  mix_strategy: weighted_random
  sources:
    - name: web
      path: /data/web.lance
      shuffle_mode: global
      resample: true
      weight: 7
    - name: code
      path: /data/code.lance
      shuffle_mode: global
      resample: true
      weight: 3
```

Supported strategies are `concat`, `round_robin`, `weighted_round_robin`,
`random`, and `weighted_random`. Weights select raw rows, not tokens; token-share
targets should account for each source's mean tokens per row. Avoid `concat` when
an earlier child has `resample=true`, because that child never exhausts. Per-source
`sample_fraction` is supported for finite or unshuffled sources; shuffled,
resampled sampling currently waits for mvp-dataset PR #28.

After raw-row mixing, tokenize, and packing, complete packs can optionally be
reordered with a bounded buffer shuffle (does not shuffle tokens inside a pack or
change source mixture weights):

```yaml
data:
  post_mix_shuffle:
    enabled: true
    buffer_size: 10000
    initial: null   # default: fill the buffer first
    seed: null      # default: derived from dataset runtime seed
```

Training data guards use `skip` mode for malformed rows, samples, and finalized
packs. Evaluation datasets and internal dummy batches use `failfast`, so invalid
evaluation inputs stop immediately instead of changing the measured dataset.

KingLLM always maps each mixed raw row's `__source__` name (or the sole source
name on single-source runs) to a deterministic ID in `data.sources` order, then
expands that ID across packed tokens as `metadata.token_source_ids` (padding
uses `-1`). The collator also derives `metadata.source_input_token_counts` and
`metadata.source_loss_token_counts`; `metadata.loss_token_source_ids` keeps
loss-target attribution aligned through optional context-parallel slicing. All
non-forward fields live under the second-level `metadata` mapping and are never
passed to model forward.

Packed `metadata.sample_records` retains each raw row's configured sample ID,
source name, global/local row index, source file/key, token chunk, and
packed-token count. `metadata.sample_spans` maps exact token ranges back to
those records; missing source fields remain nullable.

The shared `TokenMixHook` accumulates these counts across gradient-accumulation
windows, SUM-reduces them across data-parallel ranks, and logs cumulative
`mix/<source>/input_tokens_total`, `input_ratio`, `loss_tokens_total`, and
`loss_ratio` metrics. Its cumulative state is persisted through the standard
checkpointable Hook state.

`data.packing_isolate_samples` controls sample isolation as one semantic unit.
When enabled, packed samples use block-causal attention, reset position IDs at
each sample boundary, and exclude cross-sample next-token loss. When disabled,
the pack is one continuous token stream.

The nested metadata contract is identified by `metadata.schema_version`.

## Checkpoints

KingLLM temporarily uses `recipes.kingllm._temp.checkpoint_manager.CheckpointManager`
until the shared engine checkpoint-manager refactor lands. The manager writes
versioned DCP checkpoints through a hidden staging directory, validates a
completion marker, atomically publishes the final directory, updates run and
experiment `latest` pointers, and applies retention only after publication.

`checkpoint.async_save=true` enables DCP asynchronous writes; the next save,
the final forced save, and engine disposal wait for pending work and propagate
failures across ranks. `checkpoint.keep_n=-1` disables retention. Optional
`checkpoint.storage_root` publishes each committed checkpoint as an immutable
UniFS generation under `<root>/<experiment>/<run_id>/checkpoints/`.

Each checkpoint contains model and optimizer DCP state, shared loop/scheduler/
scaler state, rank-local RNG/data-iterator/Hook state, topology metadata, and,
when `hf_enable=true`, full safetensors weights plus configured Hugging Face
config/tokenizer/processor sidecars. Full training resume requires an identical
topology; model-only load permits DCP data-parallel resharding but rejects tensor-
parallel size changes.

## Run

Minimal local path (single-file config):

```bash
torchrun --nproc_per_node=8 -m mvp_engine.launch --config ./recipes/kingllm/configs/train.yaml
```

Composable experiment profiles use Hydra config groups under `configs/`:

```text
configs/
  experiments/dclm.yaml   # entry: defaults → model/data/optim/parallel
  model/qwen3_8b.yaml
  data/dclm.yaml
  optim/pretrain.yaml
  parallel/fsdp_shard.yaml     # FSDP only
  parallel/fsdp_shard_tp.yaml  # FSDP + tensor parallel
```

```bash
torchrun --nproc_per_node=8 -m mvp_engine.launch \
  --config ./recipes/kingllm/configs/experiments/dclm.yaml
```

CLI can swap a whole group or patch fields:

```bash
# group override (must match a file under configs/<group>/)
... --config ./recipes/kingllm/configs/experiments/dclm.yaml model=qwen3_8b
... --config ./recipes/kingllm/configs/experiments/dclm.yaml data=dclm

# field override
... --config ./recipes/kingllm/configs/experiments/dclm.yaml optim.lr=1e-4
... --config ./recipes/kingllm/configs/experiments/dclm.yaml data.max_seq_len=2048
```

Override for real training on the monolithic smoke config, for example:

```bash
torchrun --nproc_per_node=8 -m mvp_engine.launch \
  --config ./recipes/kingllm/configs/train.yaml \
  data.sources.0.path=./data/<lance-dataset>/meta.json \
  model.pretrained_model_name_or_path=Qwen/Qwen3-8B-Base
```

`train.yaml` defaults to FlashAttention 2. Packed text batches pass varlen
sequence metadata to FA2; set `model.attn_implementation=sdpa` or `eager` to use
the 4D block-causal mask fallback.

## FSDP2 contiguous prefetch

When `parallel.data_parallel.prefetch=true` (default in `train.yaml`),
`KingllmParallelPlanProvider` installs one-step contiguous edges on
`Qwen3DecoderLayer`:

- forward: `layer[i] -> layer[i+1]`
- backward: `layer[i] -> layer[i-1]`

Disable with `parallel.data_parallel.prefetch=false` to keep only PyTorch FSDP2
implicit/default overlap. Prefetch does not change model math.

## Tensor parallel

TP lives in the Hydra parallel group `fsdp_shard_tp` (not in monolithic
`train.yaml` or plain `fsdp_shard`). Activation is `parallel.mesh.tensor > 1`
only; there is no `tensor_parallel.enabled` flag. FSDP2 `shard` must resolve
to > 1 when tensor > 1.

```bash
# Composable experiment: swap the parallel group
torchrun --nproc_per_node=8 -m mvp_engine.launch \
  --config ./recipes/kingllm/configs/experiments/dclm.yaml \
  parallel=fsdp_shard_tp

# Or override mesh fields on that group as needed
... parallel=fsdp_shard_tp parallel.mesh.tensor=4
```

Default `fsdp_shard_tp` is `replicate=1`, `tensor=2`, `shard=-1` (remaining
devices). On 8 GPUs that yields shard=4.

`KingllmParallelPlanProvider` shards `Qwen3Attention` (`q/k/v` col, `o` row) and
`Qwen3MLP` (`gate/up` col, `down` row). Dataloading uses DP dims only
(`replicate`/`shard`), so tensor ranks in the same group see identical batches.
Attention/KV head counts must be divisible by the TP size.

## Notes

- This recipe does NOT pin the transformers version; it uses the engine's
  current install (verified to support Qwen3). It is therefore a *better-result*
  experiment, not a bit-exact reproduction of any external baseline.
- Default `seed=42` is used for random model initialization, but exact
  random-init parity is not guaranteed across library versions.
