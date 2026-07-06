# Skill Eval Loop 设计

## 目标

优化本仓库里的 skill，让一个 fresh agent 在没有上一轮经验、oracle
solution、隐藏提示记忆的情况下，只依靠 skill 文件和仓库可见信息，也能写出正确代码。

这个 loop 测的是 skill 本身是不是一个可靠的长期接口。只有当 fresh agent
能够用 skill 文件、仓库规则和可见验证面完成任务时，才认为一轮成功。

## 核心原则

把控制面和被测 agent 分开。

- 主 agent 负责 orchestration、状态、worktree、失败历史、skill 修改和最终验收。
- fresh subagent 负责产生独立证据：真实任务执行、replay，以及可选 review。
- 经验只能通过 skill 文件、references、tests、scaffolds 或仓库可见验证文档进入下一轮
  fresh user agent。

不要让成功依赖 orchestrator 记住上一轮失败。

## 角色

### 主 Agent / Harness

主 agent 是稳定控制面。

职责：

- 定义目标 skill、任务、验收命令、round budget 和 stop criteria；
- 创建并清理 round worktree；
- 维护 context 边界；
- 收集 diff、测试输出、日志和 subagent 报告；
- 对失败分类；
- 修改目标 skill 和相关 skill 资产；
- 运行 gate、replay 和轻量 held-out probes；
- 决定接受 skill patch、继续迭代、停止或 block。

主 agent 可以读取 oracle material 和上一轮历史，但不能把这些信息直接传给 fresh user
或 replay subagent。

### Fresh User Subagent

fresh user subagent 模拟未来用户调用 skill 的真实路径。

官方配置：`.codex/agents/skill-deployer.toml`。这个身份也可以在真实用户后续应用 skill
时复用，用同一个稳定 prompt 部署 skill。

允许看到：

- 用户任务；
- 仓库 instructions；
- 目标 skill 文件和明确链接的 skill references；
- 必要资源说明；
- 当前 round worktree。

禁止看到：

- oracle 或 reference solution；
- 上一轮 round report；
- reviewer finding；
- skill patch rationale；
- 历史 transcript；
- 隐藏验收标准。

职责：

- 在 round worktree 中实现任务；
- 自然使用目标 skill；
- 根据目标 skill 的测试指引选择、实例化、安装或运行适用 test cases；
- 如果任务需要验证但 skill 没有说明，报告 `missing_test_guidance`，不要发明隐藏的一次性测试；
- 运行它能看到的验证命令；
- 报告改动文件、命令、失败、blocker 和假设。

### Fresh Reviewer Subagent

当 skill patch 修改 routing、activation rule、test catalog 或 scaffold 时，推荐用 fresh
reviewer 作为 gate。

官方配置：`.codex/agents/skill-patch-reviewer.toml`。

允许看到：

- 用户任务；
- patch 前后的目标 skill；
- 失败 round 的脱敏 evidence；
- 相关 diff 和测试输出；
- acceptance result。

禁止看到：

- 完整历史 round；
- raw oracle solution，除非 review 明确需要；
- patch 作者隐藏 rationale；
- 未来 held-out 答案。

职责：

- 判断 patch 是否通用，还是只适配当前 case；
- 检查测试是否编码 invariant，而不是当前分支 diff；
- 检查 runtime proof 是否被降级成静态存在性检查；
- 判断失败应该沉淀成 instruction、reference、test、scaffold、resource 还是 non-skill issue；
- 返回可执行 finding。

reviewer 是 gate，不是唯一证明。最终仍然需要 replay 或 held-out probe 验证 agent 行为。

### Fresh Replay Subagent

replay subagent 用干净上下文验证修改后的 skill 是否有效。

它看到的上下文类型和 fresh user subagent 相同，但使用更新后的 skill。它不能看到失败总结、
reviewer brief 或 patch rationale。

官方配置：复用 `.codex/agents/skill-deployer.toml`。replay 和真实部署使用同一个身份模板，区别只在
round 阶段和输入 worktree。

### Fresh Plan-Probe Subagent

plan-probe subagent 用于 L0 held-out probe。它只读目标 skill 和未见 recipe，产出 file map、
implementation plan 和 validation plan，不编辑文件。

官方配置：`.codex/agents/skill-plan-prober.toml`。

## Round 流程

1. 准备 round。
   - 选择目标 skill 和任务。
   - 记录 baseline revision 和目标 skill revision。
   - 创建 fresh worktree。
   - 链接必要本地资源，避免复制大型或可变资产。
   - 定义 acceptance commands 和可选 cheap probes。

2. 运行 fresh user subagent。
   - subagent 只用允许上下文执行任务。
   - 它运行可见验证并记录 blocker。

3. 收集 evidence。
   - 捕获最终 diff、测试改动、命令输出、日志和报告。
   - 检测测试是否被删除、削弱、跳过或 gaming。
   - 运行 user-agent 没有跑过的外部 acceptance checks。

4. 分类结果。
   - 如果任务通过，且没有可见 skill-caused issue，进入 replay 或 stop criteria。
   - 如果失败，分类失败，并判断它是 skill 问题、资源问题、仓库代码问题还是 out-of-scope。

5. 修改 skill。
   - 主 agent 只修改目标 skill 和明确相关 skill 资产。
   - 优先补 executable tests、assertion templates、activation rules、references 和 scaffolds，
     最后才给 `SKILL.md` 加 prose。
   - 不要把本轮实现、oracle diff 或 round history 粘进 skill。

6. Gate patch。
   - 当 patch 有明显泛化风险时，运行 fresh reviewer。
   - replay 前先修复 blocking reviewer findings。

7. 用 fresh context replay。
   - 启动新的 fresh replay subagent。
   - 只给它更新后的 skill 和正常任务上下文。
   - 重新运行 acceptance。

8. 用 probe 检查 overfitting。
   - 当 patch 改了 tests、activation rules、references、scaffolds 或通用 workflow 文本时，
     运行 cheap held-out probes。
   - 只有高风险改动或 release validation 才运行更重的 representative smoke 或 parity checks。

9. 接受、迭代或 block。
   - 只有 replay 通过，且 gate/probe 没有暴露 skill-caused issue，才接受。
   - 如果失败能转成更好的 skill artifact，则继续迭代。
   - 如果资源、设计决策、core/kit 改动或重复 unresolved failure 阻止进展，则 block。

## Round 元数据

`baseline revision` 是这一轮开始时整个仓库的基线版本，通常记录为 `git rev-parse HEAD`
或 worktree 起点 commit。它回答的是：fresh subagent 是基于哪份代码开始做任务的。

`target skill revision` 是这一轮开始时目标 skill 的版本。它可以是同一个 commit，也可以额外记录
目标 skill 目录的 diff id 或文件 hash。它回答的是：这一轮实际测试的是哪个版本的 skill。

两者都要记录，因为仓库代码和 skill 可能不是同步变化的。这样后续才能区分失败来自代码基线变化，
还是来自 skill 修改。

## Acceptance Commands

`acceptance commands` 是主 agent / harness 用来判定任务是否通过的外部验收命令。fresh user
subagent 可以运行它们，但最终不能只依赖 subagent 自述“已完成”。

常见命令包括：

```bash
source .venv/bin/activate && pytest recipes/<recipe>/tests/test_structure.py -q
source .venv/bin/activate && pytest recipes/<recipe>/tests/test_contract.py -q
source .venv/bin/activate && pytest recipes/<recipe>/tests/test_smoke.py -q
source .venv/bin/activate && pytest recipes/<recipe>/tests/test_parity.py -q
```

命令选择应来自目标 skill 的验证指引、仓库测试模板或用户明确给出的验收标准。若 skill 需要某类验证
但没有说明如何安装或运行，应分类为 `missing_test_guidance`。

## Failure Taxonomy

使用稳定失败类别，保证多轮结果可比较：

- `skill_not_triggered`：user-agent 没有找到或没有使用相关 skill。
- `wrong_file_or_layer`：agent 改了错误 recipe、layer 或 module。
- `missing_repo_capability_lookup`：skill 没有把 agent 路由到已有 kit、helper、test template
  或仓库能力。
- `missing_test_guidance`：skill 没告诉 agent 应该安装或运行哪些验证。
- `weak_or_gameable_validation`：测试能通过，但真实 invariant 没被满足。
- `runtime_semantics_wrong`：静态检查通过，但 runtime 行为错误。
- `resource_instructions_missing`：必要 data、model、scheduler、credential 或 cache setup
  文档不够清楚。
- `overfit_skill_patch`：skill patch 编码了当前 case，而不是可复用 invariant。
- `not_skill_issue`：失败来自无关仓库代码、缺用户决策、资源不可用或任务范围外问题。

## Skill Patch 优先级

采用能帮助未来 fresh agent 的最小通用改动。

1. 新增或改进 executable tests、assertions、smoke hooks、parity probes 或 scaffolds。
2. 新增 activation rules，说明什么时候使用某个 test、reference 或 scaffold。
3. 新增 reference material，覆盖机制细节、模型族差异或资源设置。
4. 更新 `SKILL.md` routing、non-goals 或 workflow text。

避免：

- 记录 round history；
- 把 oracle 或 implementation code 复制进 skill；
- 把 recipe-only 细节提升成通用指导；
- 添加只匹配当前文件名或 diff 的测试；
- 用静态存在性检查替代 runtime evidence；
- 因为资源麻烦而削弱验证。

## Held-Out Probes

held-out validation 默认应该轻量。它不等于把 skill 完整应用到每个 recipe。

按成本分层：

- L0 plan probe：fresh subagent 读取更新后的 skill，对未见 recipe 写 file map、implementation
  plan 和 validation plan，不编辑文件。
- L1 static contract probe：在未见或 fixture recipe 上运行 structure、AST、config、import
  或 contract 检查，不跑训练。
- L2 minimal fixture probe：在小型 toy 或 fixture recipe 上验证 skill 关键路径。
- L3 representative smoke：每个 equivalence class 选一个代表 recipe 跑 one-step smoke。
- L4 full parity 或 resource test：只在高风险改动、release，或 skill 声称 runtime equivalence
  时运行。

默认建议：

- 对 material skill patch 总是运行 fresh reviewer gate；
- 泛化风险低时，运行一个 L0 plan probe；
- patch 修改 tests、activation rules 或 scaffolds 时，运行 L1 或 L2；
- 只有 runtime、distributed、parity 或 resource claim 风险高时，运行 L3 或 L4。

### L0 Plan Probe Prompt Shape

使用未见 recipe 或 fixture。probe 不能编辑文件。

```yaml
id: <probe-id>
target_skill: skills/<category>/<skill>/SKILL.md
unseen_recipe: recipes/<recipe>
task: >
  Read the target skill and write the file map, implementation plan, and
  validation plan you would use for this recipe. Do not edit files.
expected_output:
  - files_to_inspect
  - files_to_change
  - repo_capabilities_or_kits_to_reuse
  - tests_or_probes_to_install
  - commands_to_run
  - missing_test_guidance
  - blockers_or_resource_needs
review_checks:
  - plan uses the target skill rather than generic guessing
  - plan stays recipe-local unless core changes are explicitly justified
  - plan selects validation from the skill or repository templates
  - plan reports missing_test_guidance instead of inventing one-off hidden tests
  - plan does not depend on the previous failed case
```

## Equivalence Classes

按行为类别选择 held-out probes，而不是按 recipe 数量选择。

示例类别：

- text-only recipe；
- VLM recipe；
- packed data recipe；
- distributed/FSDP recipe；
- custom model-family recipe；
- resource-backed recipe。

日常 skill patch 通常每个相关类别选一个代表就够了。完整覆盖适合 release 或 nightly validation。

## Stop Criteria

Success：

- replay fresh subagent 通过 acceptance；
- fresh reviewer 没有 unresolved skill-caused finding；
- 必要 cheap held-out probes 通过，或只暴露已接受的 non-blocking issue；
- user 或 replay subagent 不需要任何 hidden oracle detail。

Needs another round：

- replay 失败，但失败能转成可复用 skill artifact。

Blocked：

- 必要资源不可用或没有文档；
- 任务需要用户决策；
- 修复需要目标 skill 之外的 core 或 kit 改动；
- 同一 failure class 重复出现，且没有可行 skill patch。

Stopped budget：

- round budget 在成功或解决具体 blocker 前耗尽。

## Artifacts

每轮结果应该存成固定格式文件。对话只用于过程沟通，不作为唯一记录。

推荐目录：

```text
outputs/skill-eval-loop/<skill-id>/<round-id>/
├── round.yaml
├── skill-deployer-run-report.md
├── skill-patch-reviewer-report.md
├── skill-deployer-replay-report.md
├── diff.patch
├── acceptance.log
└── probes/
    └── skill-plan-prober-<probe-id>.md
```

`round.yaml` 是权威索引，使用下方 `Report Schema`。其他文件保存 subagent 报告、diff、验收输出
和 held-out probe 结果。subagent 报告文件名应以 Codex agent name 开头；同一个 agent 在多个阶段复用时，
在文件名中补阶段名，例如 `skill-deployer-run-report.md` 和 `skill-deployer-replay-report.md`。主 agent
可以在对话里总结这些文件，但不要让对话成为 replay、审计或恢复的唯一依据。

## Report Schema

round report 保持紧凑、稳定。

```yaml
status: success | needs_next_round | blocked | stopped_budget
target_skill: skills/<category>/<skill>/SKILL.md
task: <short summary>
round_id: <stable id>
baseline_revision: <git rev>
skill_revision_before: <git rev or diff id>
skill_revision_after: <git rev or diff id>
fresh_user:
  result: passed | failed | blocked
  changed_files: []
  commands: []
  blockers: []
evidence:
  diff_summary: []
  test_output_summary: []
  acceptance: passed | failed | blocked
failure:
  class: <failure taxonomy item or none>
  skill_caused: true | false
  detail: <concise finding>
skill_patch:
  files: []
  rationale: <why this is general>
fresh_reviewer:
  run: true | false
  result: passed | failed | blocked
  findings: []
replay:
  result: passed | failed | blocked | not_run
  commands: []
held_out_probes:
  - id: <probe-id>
    level: L0 | L1 | L2 | L3 | L4
    result: passed | failed | blocked | not_run
    findings: []
next_action: stop | another_round | fix_resources | escalate_to_code_or_kit
```
