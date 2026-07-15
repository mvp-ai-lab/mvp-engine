# 功能类 Skill 优化闭环设计

> 状态：设计稿。本文定义 `skill-enhancement-loop`，只优化会指导 agent 为现有 recipe
> 增加或修改训练/模型功能的 skill。

## 1. 范围

### 1.1 目标 skill

目标 skill 必须满足：fresh agent 使用它后，需要修改 recipe 的代码、配置和必要测试，使某项功能正确进入
真实训练路径。

典型范围包括：

- context/tensor/sequence parallel 等并行能力；
- gradient checkpointing、model compile、kernel、prefetch；
- loss、optimizer、gradient sync、训练保护；
- 模型冻结、模型 patch、数据或多模态字段处理；
- MFU、显存、吞吐等需要接入训练路径的功能。

主 case 的证明产物是 recipe patch；secondary case 默认先产出被独立审查的具体 plan。真实现的默认改动范围是：

```text
recipes/<experiment>/
```

只有目标功能确实缺少通用 kit 能力时，才考虑修改 `mvp_engine/`；按仓库规则，这种情况必须先获得用户
确认，loop 不能自行扩大范围。

### 1.2 明确排除

本 loop 不优化：

- PR、Git、merge、review、gate 或反馈处理 skill；
- 分析报告、实验总结、文档生成或纯解释 skill；
- agent 编排、通用规划或其他 meta skill；
- 外部服务操作 skill；
- new-recipe scaffolding、纯迁移或仅做机械重构的 skill；
- 不改变训练/模型运行行为的流程类 skill。

如果目标 skill 不属于功能类，loop 返回 `not_applicable`，不尝试套用本设计。

## 2. 成功定义

核心证明对象是：

```text
固定仓库 B + 候选功能 skill S + recipe 任务 T
                         │
                         ▼
                   fresh agent A
                         │
                         ▼
                   recipe patch P
                         │
                         ▼
         冻结且独立的 judge J(B + P) = PASS
```

默认采用“一个主 case 真实现、其他 case 先计划”的混合证明：

```text
main case      -> fresh implementer -> recipe patch -> frozen judge
secondary case -> fresh plan prober -> concrete plan -> independent plan reviewer
                                          │
                                          └─ uncertain -> promote to implementation
```

成功表示：

- fresh agent 没有看到历史失败、oracle diff 或前序实现；
- agent 仅根据正常任务、仓库规则和候选 skill 完成功能代码；
- 代码复用了已有 kit，实验特定逻辑留在 recipe；
- 外部 judge 证明功能已经接入真实路径，并保持要求的原有语义；
- 主 case 和所有被提升的 case 都由 fresh agent 真正实现并通过；
- 其他 recipe 的具体计划均由独立 reviewer 通过，且没有待处理的 `escalate`；
- 没有关键验证被 skip、降级或用静态检查冒充运行时证明。

计划通过只证明 skill 能转移为一个可执行方案，不证明该 recipe 已运行或代码正确。成功声明只适用于预先
声明的 capability tags，且必须分开报告 `implementation_verified` 和 `plan_reviewed`。

## 3. 基本对象

### 3.1 Target bundle

优化单位是完整的目标 skill bundle，包括：

- `SKILL.md`；
- references；
- tests、hooks、templates、scaffolds 或 scripts；
- 其他显式关联的 skill 资产。

每个 candidate 使用整个 bundle 的内容 digest 作为 ID。bundle 任意实质变更都会产生新 candidate，并使旧
candidate 的验证结果不能用于最终成功。

### 3.2 Case

一个 case 定义“让 fresh agent 把目标功能应用到某个 recipe”的完整任务。它额外声明：

- `case_mode: implementation | plan_probe`；
- `role: main | secondary | reserve`；

- 固定 base revision；
- 用户风格的功能任务 prompt；
- 目标 recipe；
- capability tags；
- 允许的改动范围；
- 功能不变量和所需 proof；
- 资源与验收命令。

### 3.3 Trial

Implementation trial 是某个 candidate 在实现 case 上的一次独立执行：

```text
candidate skill + case + clean workspace + fresh agent + frozen judge
```

默认只有主 case 运行 trial。Secondary case 先由 fresh plan prober 产生计划，再由另一个 fresh plan reviewer
审查；无法从计划确认正确性的 case 会提升为 implementation trial。Skill 一旦修改，所有受影响的 trial、
plan 和 review 都必须基于新 candidate 重建，不能继承旧 recipe 代码或计划。

### 3.4 Judge

Judge 是由 loop harness 控制的外部验收，不受 target skill 或 fresh agent 控制。Agent 自己新增的测试、
报告或“完成”声明只能作为辅助证据。

## 4. Eval contract

第一次修改 target skill 前，必须冻结一个功能验收契约：

```yaml
target_skill: skills/parallel/context-parallel
base_revision: <tree-or-commit>

capability:
  statement: <the runtime/training capability being added>
  tags: [vlm, packed, distributed]

allowed_changes:
  - recipes/<experiment>/**
forbidden_changes:
  - mvp_engine/**
  - skills/**

invariants:
  - id: media_rows_are_context_local
    critical: true
    applies_when: [vlm]
    proof: [smoke]
  - id: cp_preserves_training_semantics
    critical: true
    applies_when: [distributed]
    proof: [impact]

cases:
  - id: cp_vlm_dev
    split: dev
    role: main
    case_mode: implementation
    promoted: false
    recipe: recipes/<recipe>
    allowed_changes: [recipes/<recipe>/**]
    tags: [vlm, packed, distributed]
    covers:
      - media_rows_are_context_local
      - cp_preserves_training_semantics
    prompt_digest: <sha256>
    judge_revision: <sha256>
    resources:
      mounts:
        - id: dataset
          source: /shared/data/example
          access: read_only
          digest: <sha256>
      compute: [gpu, slurm]
  - id: cp_text_secondary
    split: heldout
    role: secondary
    case_mode: plan_probe
    promoted: false
    recipe: recipes/<another-recipe>
    allowed_changes: [recipes/<another-recipe>/**]
    tags: [packed, distributed]
    covers: [cp_preserves_training_semantics]
    prompt_digest: <sha256>
    judge_revision: <sha256>
    resources: {mounts: [], compute: []}

isolation:
  snapshot: git_archive
  sandbox: bubblewrap
  agent_network: shared
  judge_network: isolated
  enforcement: strict

budget:
  max_candidates: 4
  max_fresh_trials: <derived-from-required-cases>
  max_infra_retries: 1
  max_expensive_trials: <derived-from-smoke-and-impact-proofs>
```

冻结前建立 `case -> invariant -> proof` coverage ledger：

- 每个 critical invariant 都有适用条件和明确 proof；
- 一个主实现 case 覆盖代表性端到端路径，其他 tag/recipe 至少有独立计划审查；
- 每个 case 的资源在开始前可解析；
- 预算足以完成所有必需 case 和 proof；
- tolerance、对比关系和通过标准在看到 candidate 结果前确定。

如果 task、base、关键 invariant 或 judge 改变，提升 `eval_revision`，并使受影响的旧 trial 失效。不能因为
candidate 失败而放宽目标。

## 5. Case 设计

### 5.1 两种执行模式与三类 split

- `implementation`：fresh implementer 真正修改 recipe，运行 visible validation，并由外部 judge 裁决。
- `plan_probe`：fresh prober 只形成 repository-specific 实现计划，再由独立 reviewer 审查。

- `dev`：用于暴露和修复 skill 问题，editor 可以看到完整失败证据。
- `regression`：近邻 recipe，用于检查修复后 guidance 是否仍可转移。
- `held-out`：在最终 candidate 前不参与 skill patch，用于独立检查跨 recipe 计划。

Case 按 capability tags 选择，而不是按 recipe 数量选择。标签可以重叠，例如一个 VLM packed recipe 可以同时
覆盖 `vlm`、`packed` 和 `distributed`。

默认恰好一个 `role: main` case 使用 implementation；其他 case 先使用 plan probe。Plan reviewer 遇到新模型/
模态机制、陌生 data ownership、distributed ordering、custom dispatch、core change、缺失验证或高风险假设时，
必须返回 `escalate`。随后 case 改为 implementation、记录 `promoted: true`、提升 eval revision 并真实现。

### 5.2 Held-out 消费

在第一次 skill patch 前冻结 primary held-out、reserve pool 和消费顺序。若 held-out 失败：

1. 将该 case 标记为 `consumed`；
2. 若是计划 case，先提升为 implementation；允许 editor 查看执行失败后再修复；
3. 严格按预定顺序启用下一个 reserve；
4. 原 case 后续只能算 regression，不能继续作为 held-out。

Reserve 耗尽时返回 `inconclusive`，不能宣称完整成功。严格 held-out 应存放在 editor 和 fresh runner 不可读
的 evaluator 空间；做不到机械隔离时记录 `best_effort`。

### 5.3 触发验证

默认主实现 case 可以显式指定目标 skill。若还要优化自动触发能力，增加 implicit plan case；触发 probe
不能替代主 case 的功能实现 trial。

## 6. 功能 Judge

### 6.1 两类证据

- Visible validation：目标 skill 指导 fresh agent 安装或运行的测试，用于 agent 自修复。
- Hidden judge：harness 在 agent 完成后运行的冻结检查，用于最终裁决。

Visible validation 可以成为 judge 的一部分，但不能是唯一证据，因为 draft skill 的测试本身也可能不完整。

### 6.2 仓库测试层

本设计使用仓库约定的分层验证：

1. `recipes/<recipe>/tests/test_structure.py`
   - 文件、配置、import、registry 和功能接入表面；
   - 不能证明 runtime、数值等价、显存或吞吐。
2. `recipes/<recipe>/tests/test_smoke.py`
   - 真实的一步训练路径；
   - 通过 runtime hook/observation 证明功能确实执行；
   - 不能单独证明数值等价或性能收益。

3. 可选 `recipes/<recipe>/tests/test_contract.py`
   - AST、source、data-flow 或快速语义约束；
   - 不运行训练，也不能代替 runtime smoke。
4. 可选 `test_parity.py` 或 `tests/skills/<skill-id>/test_<impact>.py`
   - 运行真实 variants，比较预先声明的数值、显存、吞吐或兼容性关系。

只有 recipe test surface 必须变化时才修改累计测试；缺失时从 `tests/templates` 创建。

当 structure 和 smoke 无法证明功能预期效果时，增加 recipe-local impact test：

```text
recipes/<recipe>/tests/skills/<skill-id>/test_<impact>.py
```

例如：

- `test_numerical_equivalence.py`；
- `test_memory_impact.py`；
- `test_checkpoint_compatibility.py`。

### 6.3 Proof ladder

| Proof | 证明内容 | 适用情况 |
|---|---|---|
| P0 preflight | scope、import、配置与测试入口可用 | 所有 implementation case |
| P1 structure | 功能入口、配置和注册表面存在 | 静态接入 |
| P2 contract | AST/source/data-flow 快速语义约束 | 不运行训练的快速约束 |
| P3 smoke | 功能在真实一步训练中执行 | runtime 功能 |
| P4 parity/impact | 数值、显存、吞吐、兼容性关系 | 声明效果时 |

关键 runtime invariant 不能只用 P1。Smoke 运行成功但未观察到目标行为属于 vacuous smoke。Impact 未运行、
blocked 或对比两个 no-op 路径都不是 PASS。

### 6.4 Judge 校准

Judge 在第一次 skill patch 前校准，并绑定 `judge_revision`：

- 已知正确实现或正向控制必须通过；
- 每个关键 check 至少能拒绝一个合理错误实现；
- mutation 必须因目标 invariant 失败，而不是因 import、syntax、setup 或 timeout 失败；
- `skip`、`xfail`、空数据、空参数化、not-run 和 timeout 一律不是 PASS；
- tolerance 和预期方向不能在看到结果后调整。

Mutation 只在 judge 新建或变化时运行，不对每个 skill candidate 重复。

## 7. 隔离与角色

### 7.1 Controller / skill editor

主控负责 eval contract、candidate、失败归因和 target skill patch。它不能修复 fresh agent 生成的 recipe
代码；每个 trial 的实现都是一次性证据。

Controller 必须使用以下预定义 subagents：

- `skill-enhancement-loop-implementer`：主 case 和被提升 case 的真实现；
- `skill-enhancement-loop-plan-prober`：每个 secondary recipe 的 fresh 计划；
- `skill-enhancement-loop-plan-reviewer`：独立审查每个计划；
- `skill-enhancement-loop-judge-calibrator`：仅 judge 新建或 revision 改变时运行；
- `skill-enhancement-loop-implementation-reviewer`：仅语义冲突或 deterministic judge 不足时运行；
- `skill-enhancement-loop-patch-reviewer`：material bundle patch 和最终晋级时运行。

定义统一位于 `.codex/agents/skill-enhancement-loop-*.toml`。不得用临时通用 prompt 替代。

### 7.2 Fresh functional-skill user

每个 implementation trial 必须：

- 使用无历史上下文的新 agent；
- 从固定 base 创建干净、一次性的 checkout；
- 以只读方式提供正常 skill catalog，其中 target bundle 替换为当前 candidate；
- 只看到正常任务、仓库规则、candidate skill、visible validation 和资源说明；
- 看不到 oracle、hidden judge、前序实现、失败归因或 skill patch 理由；
- 只修改 case 允许的 recipe 代码、配置和测试；
- 使用主仓已有 `.venv`，不创建或同步新环境；
- 独立运行 visible validation 并自修复，然后提交最终 recipe diff。

整个 skill catalog 必须只读。普通 `git worktree` 会共享 refs 和历史，只能算 best-effort。

### 7.3 独立 tree snapshot

严格 trial 不直接使用普通 worktree，而从固定 base 导出不含 `.git` 的文件树：

```bash
base=<base-commit>
snapshot=<shared-storage>/skill-enhancement-loop/<session>/workspaces/<trial-id>

mkdir -p "$snapshot"
git archive "$base" | tar -x -C "$snapshot"
rsync -a --delete <candidate-skill-dir>/ "$snapshot/<target-skill-dir>/"

git -C "$snapshot" init
git -C "$snapshot" add -A
git -C "$snapshot" \
  -c user.name=skill-enhancement-loop \
  -c user.email=skill-enhancement-loop@local \
  commit -m "trial baseline"
```

这样 trial 内的新 `.git` 只包含 base tree 加 candidate skill，不包含：

- 主仓 refs、reflog、remote 或 object alternates；
- oracle/reference branch；
- 前序 trial；
- `outputs/skill-enhancement-loop` 中的 session artifacts；
- 主 checkout 的 staged、dirty 或 untracked 文件。

Candidate skill 必须在初始化 trial Git baseline 前覆盖进去，使 `git diff` 只显示 fresh agent 的 recipe patch。
`git archive` 不包含未提交文件、Git LFS 实体和 submodule 内容；candidate skill、LFS 资源和 submodule 必须由
harness 显式注入，并记录 digest。

Snapshot 必须位于 Slurm compute node 可见的共享存储，不能放在 `/tmp`。但 snapshot 路径的父目录不应
暴露给 fresh agent。

### 7.4 Bubblewrap 文件系统隔离

本仓库默认使用 `bubblewrap`（`bwrap`）建立轻量 mount/user/pid namespace。当前环境已检测到
`bwrap 0.6.1`，unprivileged user namespace 可用；在 Codex 外层 sandbox 之外的最小探测已通过。

核心策略是：

- 整个 snapshot 只读挂载到 `/workspace`；
- 仅 case 允许修改的 `recipes/<experiment>/` 目录覆盖为可写；
- 主仓 `.venv` 只读挂载到 `/venv`；
- scratch 单独可写；
- 主仓 checkout、主仓 `.git`、其他 recipe workspaces、oracle 和 session artifacts 不挂载；
- 不使用 `--ro-bind / /`，因为“全盘只读”仍会泄漏 oracle 和历史；
- 清空环境变量，只传入运行所需 allowlist；
- agent 需要连接模型服务时保留网络，纯本地 judge 默认隔离网络。

示意命令：

```bash
snapshot=<trial-snapshot>
recipe_rel=recipes/<experiment>
scratch=<trial-scratch>
main_repo=/home/c84391361/projects/mvp-engine/main

bwrap \
  --unshare-all \
  --share-net \
  --die-with-parent \
  --new-session \
  --proc /proc \
  --dev /dev \
  --tmpfs /tmp \
  --ro-bind /usr /usr \
  --ro-bind /etc /etc \
  --symlink usr/bin /bin \
  --symlink usr/lib /lib \
  --symlink usr/lib64 /lib64 \
  --symlink usr/sbin /sbin \
  --ro-bind "$snapshot" /workspace \
  --bind "$snapshot/$recipe_rel" "/workspace/$recipe_rel" \
  --ro-bind "$main_repo/.venv" /venv \
  --bind "$scratch" /scratch \
  --clearenv \
  --setenv HOME /tmp \
  --setenv PATH /venv/bin:/usr/bin:/bin \
  --setenv PYTHONDONTWRITEBYTECODE 1 \
  --chdir /workspace \
  -- <fresh-agent-command>
```

实际 wrapper 应根据系统布局处理 `/bin`、`/lib*` 和 agent binary，并只注入必要凭据。使用现有虚拟环境时
优先执行 `/venv/bin/python -m pytest`，避免 venv console script 的 shebang 指向主仓绝对路径。

Bubblewrap 必须包住 fresh agent 的全部 filesystem/shell 工具。只在 judge 或 `pytest` 外面套一层
`bwrap`，但允许 agent 使用未隔离的文件工具读取主仓，不能算严格隔离。若当前 agent runtime 不能被
`bwrap` 包装，只能记录 `isolation: best_effort`。

### 7.5 Network、GPU 与 Slurm

- Fresh agent 本身需要模型服务网络时使用 `--unshare-all --share-net`。
- 不需要网络的本地 judge 去掉 `--share-net`，使用独立 network namespace。
- GPU/Slurm judge 由 harness 在 `srun` 分配的 compute 环境内运行，并只挂载 trial snapshot、hidden judge
  和明确资源；不要把 hidden judge 暴露给 fresh agent。
- 如果 compute node 也使用 `bwrap`，先在该节点探测 user namespace，并显式挂载可见 GPU device、Slurm
  socket/credential 和所需库。
- 当前 Codex 外层 sandbox 会阻止嵌套 namespace 的部分操作；正式 loop 应通过允许 namespace 的 executor
  启动 `bwrap`，不能把这个错误误判为功能 skill 失败。

### 7.6 隔离等级与 fallback

| 方式 | 等级 | 说明 |
|---|---|---|
| tree snapshot + `bwrap` allowlist | `strict` | 默认推荐；主仓和 evaluator 数据不可见 |
| tree snapshot + Landlock/受限 container | `strict` | 可替代，但必须有机械路径 allowlist |
| tree snapshot，无 filesystem enforcement | `best_effort` | 只有提示词约束，不能支撑强 held-out 声明 |
| 普通 `git worktree` | `best_effort` | 共享 Git refs/objects，可能读取 oracle branch |

`systemd-run --user` 可作为主机支持相应 namespace/ACL 属性时的 fallback。裸 `unshare`、`chmod -w`、最终
hash 检查或“禁止读取”提示词本身都不构成严格隔离。

### 7.7 Independent judge

Judge 优先是确定性命令。只有 oracle 语义无法完全由测试表达、最终 skill patch 存在明显过拟合风险，或
结果发生冲突时，才增加独立 reviewer。Reviewer 不能替代 structure、smoke 或 impact 证据。

## 8. 闭环算法

### Phase A：Preflight

1. 搜索 `mvp_engine/kit/`、`mvp_engine/`、相关 `skills/` 和目标 recipe。
2. 确认目标功能已有 kit/helper；recipe 只保留实验特定 glue。
3. 定义 capability tags、critical invariants、case、proof、资源和预算。
4. 冻结 judge、held-out/reserve 和 eval contract。

### Phase B：Baseline

使用 `skill-enhancement-loop-implementer` 将当前 target skill `S0` 在 main case 上真实现一次。Baseline 用于
记录起点、暴露第一个可操作失败，并衡量候选 skill 是否改善；它本身不是通过门槛。若已有完全匹配 base、
skill、prompt、agent config 和 judge digest 的可信结果，可以复用。

### Phase C：Evaluate

1. 按 7.3 从 base 创建独立 tree snapshot，并注入 candidate skill。
2. 按 7.4 生成 mount/env allowlist，在 `bwrap` 内启动 fresh agent 的全部工具。
3. `skill-enhancement-loop-implementer` 独立实现功能并运行 visible validation。
4. Harness 检查 snapshot baseline、改动范围、skill digest、隔离记录和最终 recipe diff。
5. Harness 在 agent sandbox 之外运行冻结的 structure/contract/smoke/parity/impact/hidden checks。
6. 记录 `pass | fail | blocked | invalid`，保存证据并销毁 workspace。

### Phase D：Diagnose and patch skill

先确定 owner：

| Owner | 典型问题 | 动作 |
|---|---|---|
| `skill.trigger` | agent 未发现目标功能 skill | 改 description 或入口路由 |
| `skill.guidance` | 缺少判断条件、步骤或稳定机制知识 | 精简流程，补 checklist/reference |
| `skill.validation` | visible tests 无法发现错误或静默 skip | 修测试、hook、impact scaffold |
| `agent.variance` | 指令明确但一次性偏离 | 固定其他变量后最多仲裁重跑一次 |
| `harness.judge` | 正控失败、环境错误、错误归因 | 修 judge，提升 eval revision，旧结果作废 |
| `resource.unavailable` | 数据、模型、GPU、Slurm 不可用 | 解决资源或 blocked，不弱化验证 |
| `repo.capability` | 正确实现需要缺失 kit/core 改动 | blocked，并请求用户确认 core 范围 |
| `diagnosis.unknown` | 证据不足 | 补最小诊断，不盲目扩写 skill |

只有 task、base、judge、agent config 固定，并且 old/new skill 反事实支持时，才记为
`skill.confirmed`；否则是 `skill.probable`。

Skill patch 必须对应一个明确假设：

```text
通用失败 -> skill 缺口 -> 最小 bundle 改动 -> judge 中预期变化
```

按根因选择改动位置：

- 触发问题：frontmatter/description；
- 决策或路由问题：`SKILL.md` 的短 workflow/checklist；
- 稳定机制知识缺失：reference；
- 重复机械错误：template/scaffold/script；
- 自验证不足：visible structure/smoke/impact guidance 或测试资产。

不得把当前 recipe diff、类名、oracle 答案或历史失败写进通用 skill。

Material bundle patch 由 `skill-enhancement-loop-patch-reviewer` 检查过拟合、evaluation leak、验证降级和指令
矛盾；机械小改可跳过。Judge 新建或改变时，由 `skill-enhancement-loop-judge-calibrator` 校准正反控。

### Phase E：Fresh verification and transfer probing

1. 生成新 candidate digest。
2. 从原始 base 重建 workspace，不继承失败 trial 的 recipe patch。
3. 用 `skill-enhancement-loop-implementer` 重跑 main case。
4. Main 通过后，每个 secondary case 使用新的 `skill-enhancement-loop-plan-prober` 生成具体计划。
5. 每个计划由新的 `skill-enhancement-loop-plan-reviewer` 独立审查。
6. `revise` 若源于通用 skill gap，回到 Phase D；若只是 plan 偏差则重新 probe，不修改 skill。
7. `escalate` case 改为 implementation，从原始 base 真实现并由 judge 裁决。
8. 最终 candidate 重跑 main、所有 promoted cases 和受影响的 plan/review，最后通过 patch reviewer。

每个 candidate 的 fresh trial 本身就是 verification，不再固定维护 run/replay 两套实现。

## 9. 效率策略

- 以 `candidate + one main trial + required plan probes` 为单位，不对每个 recipe 默认真实现。
- 一个 trial 只创建一个 disposable workspace。
- Mutation 只校准变化后的 judge。
- Patch reviewer 只用于 material skill patch 和最终晋级；semantic reviewer 只用于高风险语义或冲突结果。
- Plan probe 只证明 transfer feasibility，不计入代码正确性或 runtime proof。
- 调度顺序为：main implementation → secondary plans/reviews → escalated implementations → final rerun。
- 互不依赖的便宜 case 可以并行；GPU/Slurm case 按预设额度运行。
- 缓存只复用 base、skill、case、prompt、agent、judge 和 environment digest 全部一致的结果。

建议起始预算：

- 最多 4 个 candidate，包含 baseline；
- semantic failure 不允许无改动重复运行到偶然通过；
- 同一基础设施错误最多重试 1 次；
- 高风险或随机性功能的最终 candidate 至少 2 次独立 clean pass；
- fresh trial 和昂贵 trial 上限由必需 case/proof 反推，不使用先天不足的固定值。

## 10. 状态、证据与成功门槛

### 10.1 Session 状态

- `success`：最终 candidate 满足全部成功条件；
- `blocked`：缺资源、用户决策或未经授权的 core/kit 改动；
- `no_progress`：预算内没有可信的下一 skill patch；
- `inconclusive`：held-out 耗尽、持续 flaky 或关键证据不足；
- `stopped_budget`：达到预设资源或 candidate 上限；
- `not_applicable`：目标不是功能类 skill。

Trial 泄漏、wrong base、skill 被 runner 修改、judge revision 不匹配或证据缺失时标记 `invalid`，不得计入
成功或归因。

### 10.2 最小证据

```text
outputs/skill-enhancement-loop/<skill>/<session>/
├── eval.yaml
├── candidates/<skill-digest>.patch
├── trials/<trial-id>/
│   ├── manifest.json
│   ├── sandbox.json
│   ├── implementer-execution-context.yaml
│   ├── sandbox-implementer-execution-context.yaml
│   ├── capture.json
│   ├── recipe.patch
│   ├── judge.json
│   ├── verdict.json
│   ├── runner-report.md
│   └── logs/
├── plans/<case-id>/<candidate-digest>/
│   ├── plan.md
│   └── review.json
└── summary.md
```

`manifest.json` 绑定 base、skill、case、prompt、agent config、judge、environment 和 recipe patch digest，另记录：

- snapshot tree、candidate skill 和新 trial Git baseline digest；
- sandbox 类型与版本；
- 完整 mount/env allowlist 的 digest；
- network mode；
- `strict | best_effort` 隔离等级；
- fresh agent 与 judge 实际执行器。

`judge.json` 记录每个 invariant 的 `pass/fail/skip/not_run/invalid`、proof、命令退出码和原始日志引用。

Held-out 的原始 prompt、diff、日志和 judge 存放在 evaluator-private 位置；editor 在 case 消费前只得到签名
digest、verdict 和允许公开的 invariant ID。

### 10.3 Success gate

只有同时满足以下条件才能返回 `success`：

- 最终 candidate digest 与所有成功 trial 绑定，之后没有再修改 skill；
- 所有 critical invariants 均有要求层级的 proof；
- main 和所有 promoted implementation cases 都是 `implementation_verified`；
- 其他 secondary/reserve cases 都是 `plan_reviewed: pass`，且没有待处理的 `escalate`；
- structure、contract、smoke、parity、impact 没有适用的关键 skip/not-run/invalid；
- fresh agent 未修改 skill 或 `mvp_engine`，controller 未修补其 recipe 实现；
- 强 held-out 声明使用 `strict` 隔离；`best_effort` 只能报告受限置信度；
- runtime 声明有 smoke，数值/显存/吞吐/兼容性声明有 impact；
- 高风险功能达到规定的独立 clean pass 数；
- 没有未解决的 skill-caused critical finding。

最终报告将 `implementation_verified` 与 `plan_reviewed` 分开，不能把 plan-only recipe 写成 runtime 已验证。

## 11. CP Skill 示例

假设 CP skill 是草稿，fresh agent 将它应用到 VLM recipe 时可能遗漏视觉字段、attention dispatch 或梯度
同步。

### 11.1 Case 与 invariants

Capability 定义为：使用已有 CPKit/CP runtime，在 recipe 内增加 CP，不修改 `mvp_engine`。

Case 可以包括：

- main implementation：一个覆盖 image、packed 与 distributed 主路径的 VLM recipe；
- secondary plan probes：近邻 VLM、plain-text 和 video VLM；
- reviewer 无法确认 data ownership、custom attention 或 distributed ordering 时，将该 case 提升为真实现；
- custom-attention：只有 capability 明确包含该 tag 时才加入；
- 每个 tag 预冻结 reserve。

Critical invariants：

- context rank 处理同一逻辑 sample，global batch 不把 context/tensor 当 DP；
- token、label、position 和 image/video rows 有正确 ownership；
- model forward 实际消费 context-local media rows；
- attention runtime 真实进入 Ulysses path；
- packed topology 和 global position 语义正确；
- `sync_cp_grads` 位于 unscale/rescale 后、clip/step 前，并在 runtime 执行；
- CP-off/on 对同一逻辑 batch 满足预先冻结的数值关系。

### 11.2 对应测试

`test_structure.py` 只检查：

- CP config 可解析；
- recipe engine/model 注册和功能入口存在；
- 必需 recipe 文件和测试入口存在。

`test_smoke.py` 使用 CP=2 的最小一步训练，观察：

- media encoder 收到 context-local rows；
- 配置的 attention path 实际执行；
- gradient sync 位于真实 optimizer path；
- 数据和 batch accounting 没有明显错误。

需要证明 CP 保持训练语义时，增加：

```text
recipes/<recipe>/tests/skills/context-parallel/test_numerical_equivalence.py
```

该 impact test 比较 CP-off/CP-on 的 loss、选定梯度或参数更新，容差在运行前冻结。若还声明显存收益，再使用
独立的 `test_memory_impact.py`。

### 11.3 优化闭环

1. `S0` fresh trial 可能只切 token，遗漏 `pixel_values`；visible smoke 也可能只检查 forward 被调用。
2. Hidden judge 观察到 media encoder 仍收到 global rows，baseline FAIL。
3. 归因为 `skill.guidance + skill.validation`：skill 没要求枚举 forward-consumed dense fields，smoke 也没有
   观察 local ownership。
4. Candidate `S1` 增加通用字段发现 checklist、model-family reference 路由和 media-row runtime hook。
5. 新 fresh agent 从原 base 重新实现；不继承 `S0` recipe diff。
6. Main 通过后，对其他 recipe 生成并独立审查具体计划；高风险 plan 提升为真实现。
7. 只有最新 candidate 的 main/promoted cases 通过、其余 plans 通过且 patch review 通过，才宣称优化成功。

## 12. 建议落地形态

初版保持最小：

```text
skills/agent/skill-enhancement-loop/
├── SKILL.md
├── references/
│   └── eval-contract.md
├── assets/
│   └── eval.yaml
├── scripts/
│   └── trial_guard.py
└── tests/
    └── test_trial_guard.py
```

职责：

- `SKILL.md`：功能类范围、闭环算法、隔离和停止规则；
- `eval-contract.md`：invariant/case/proof schema；
- `eval.yaml`：最小模板；
- `trial_guard.py`：创建 tree snapshot、生成 `bwrap` allowlist、校验 digest/scope/isolation 和 fail-closed verdict。

初版脚本只生成并冻结 `bwrap` allowlist，不能把 Codex fresh runner 本身置于 namespace，因此机械报告
`best_effort`。只有未来的可信平台 executor 能包住 runner 的全部工具、绑定准确命令并产生不可伪造的真实
读写探测证据时，才允许报告 `strict`；runner 自报的 receipt 不构成证明。

`trial_guard.py` 至少测试：wrong base、残留 remote/alternates/oracle ref、skill 写入、越界修改、主仓或 session
artifact 被挂载、judge revision 不匹配、skip/not-run 被误判为 PASS，以及 recipe patch/log/verdict digest
不一致。

初版只需要用 CP 和另一项功能类 skill 完成端到端验证，不扩展到 PR、Git、分析或文档 skill。
