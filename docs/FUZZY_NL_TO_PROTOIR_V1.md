# Auto-Lab 生态最新更新汇总、模糊自然语言最全清单与 `ProtoIR v1` 编译蓝图

> 审计时间：2026-12-20（本地目录：local workspace）  
> 范围：主仓 `yaniguan/auto-lab` + 15 个被合并/关联的 sub-repo + 4 个 companion repo + `equivariant-gpu-lab`

---

## 一、GitHub 最新更新与本地拉取状态

所有干净仓库已通过 `git pull --ff-only origin main` 同步到最新 `origin/main`；主仓 `auto-lab` 存在未提交的 Sim-Studio 本地改动，已**无损保存至 `stash@{0}`** 后再 fast-forward 到最新提交，未跟踪文件完整保留。

| 仓库 | 角色 | 本地拉取前 → 最新 SHA | 新增提交数 | 最新关键更新摘要（2026-12-19 批次为主） |
| :--- | :--- | :--- | :---: | :--- |
| **`auto-lab`** | 主仓 / 统一包 | `7dd4938` → `4473800` | +2 | **#36** 新增 `ProtoIR v0` schema、`lean/AutoLabLean/ProtoIR.lean` 往返校验、引用交换研究（6,188 次单步 / 1,108 次 tip block 交换）；**#37** 优化 AC-JEPA sim-to-real、`critic.py`、`ledger.py`、`studio_server.py` |
| **`labbench-posttrain`** | Companion（后训练） | `a192ce2` → `445cd90` | +3 | **#94** 新增 `src/labpt/align/` 协议 IR↔源码对齐级联（跨度锚定、单位换算、`DEFAULTS_V1`、`tacit/endpoint/judgment` typed holes、9 组 Hoffman2 LoRA verifier SFT）；**#95** 修复 #88 环境所有权资源与 S2-hard split；**#96** GDPO step telemetry |
| **`assayfold`** | Sub (`protocol`) | `623d56c` → `517dcbd` | +1 | **#29** `export --split` 门控并按 `solute_smiles` 分区观察记录 |
| **`lab-rehearsal`** | Sub (`rehearsal`) | `8689b39` → `2810e6f` | +3 | **#57** 修复化学温度解析把 `100 C` 解析成 `0 C` 的 bug；**#58** 部分修复奖励按意图门控；Hodge 环审计性能优化 |
| **`lab-verify`** | Sub (`rehearsal.gate`) | `95b9cb9` → `1cd5bf3` | +1 | **#53** 将反例数据库接入 `autolab_wire` SQL 检查与批评估 |
| **`twinstep`** | Sub (`rehearsal.twins`) | `58d9826` → `7d24160` | +2 | **#57** 修复复合故障 `verifiable_reward` 并收紧 `trained_verifier_verdict`；修复 ruff/mypy |
| **`labshift`** | Sub (`schedule`) | `0c25440` → `d219564` | +2 | **#59** 修复 padding 分类器 token 边界并在轨迹导出检查原始可行性；ruff 排序 |
| **`stepbot`** | Sub (`hardware.opentrons`) | `fdb0ff0` → `844c6bb` | +2 | **#59** 新增环境所有的终态期望用于 wrong-target 检测；**#60** 耦合 `tight_window` 延迟与前驱活跃块 |
| **`lab-ears`** | Sub (`acoustic/protocol`) | `c9bc520` → `a779d15` | +1 | **#53** 分层/交错 OOF 校准折防止目标域切片隔离到单折 |
| **`lab-decide`** | Sub (`decision.design`) | `f86eeb8` → `a823809` | +1 | **#51** `conformal_selection_pvalues` 保守打破平局 |
| **`buy-or-make`** | Sub (`decision.sourcing`) | `1fb3685` → `d9910f1` | +1 | **#53** `RetroStarPlanner._compute_v0_heuristic` 引入 `preferred_inchikeys` 偏置 |
| **`lab-attrib`** | Sub (`decision.attrib`) | `41d9d3d` → `ff9b1a8` | +1 | **#31** 计算 BIC 间隔前去重零权重超集假设 |
| **`lab-automation-atlas`** | Sub (`decision.atlas`) | `541f41c` → `eb95d53` | +3 | **#48** fail-closed 拦截未授权日志源；规范化 Zenodo `apache2.0`；修复 Ginkgo URL |
| **`labfill`** | 已退役合并（序列填充） | `ca86aeb` → `37a0b6e` | +1 | **#56** 为 protocol DAG 新增环境所有的 prompt 保真度检查 |
| **`WignerFlow`** | Companion（等变 MD） | `c416b47` → `27acd61` | +1 | **#132** 将 `genfunc` head 视为确定性并记录求解收敛 |
| **`ouroboros-ocsr`** | Companion（结构识别） | `0aa7774` → `a616339` | +2 | **#165** GRPO 新增 `group_std_floor`/`group_mean` 优势模式与默认温度 `0.5` |
| **`lab-hands`** | Sub (`hardware.motion`) | `0fa1a77`（已最新） | 0 | 2026-12-16 之后无新提交 |
| **`lab-feet`** | Sub (`hardware.edge`) | `3d70299`（已最新） | 0 | 2026-12-16 之后无新提交 |
| **`lab-ask-why`** | Sub (`decision.why`) | `c1feaff`（已最新） | 0 | 2026-12-16 之后无新提交 |
| **`YLM`** | Companion（几何 LM） | `58273dd`（已最新） | 0 | 2026-12-10 之后无新提交 |
| **`equivariant-gpu-lab`** | 代码引用关联仓 | `7d07056`（已最新） | 0 | 无新提交 |

> [!NOTE]
> - 主仓 `auto-lab` 本地暂存区保护：`stash@{0}: On main: local-sim-studio-wip-before-pull-2026-12-20`（包含 `autolab/virtual_world/__init__.py`、`docs/sim_studio/index.html`、`scripts/build_protocol_sim_studio.py`、`site/sim/index.html`、`tests/test_protocol_multiphysics_sim.py` 的改动，因 #37 同样修改了 `sim_studio` 文件，未强行 `pop` 避免冲突）。未跟踪文件 `autolab/virtual_world/data/autolab_full_corpus_v2.json` 与 `autolab/virtual_world/full_corpus_outcome.py` 完好保留。
> - `yaniguan.github.io` 仓库在 `2026-12-20T15:22:00Z` 有推送（官网仓，本地 scratch 未克隆，如需可单独拉取）。

---

## 二、跨 Repo 语义漂移、静默回退缺陷与四套割裂 IR 审计

拉取最新代码后，在你的生态里同时存在 **4 套互不完全对齐的协议 IR** 与多处**同一模糊词被赋予相互矛盾物理值**或**静默造数**的隐患。

### 2.1 同一模糊词的跨仓定义冲突表（实证）

| 模糊词 | `FuzzyLabIR` / `ProtocolDSL.lean` / `lab-rehearsal` / `lab-verify` / `labshift` | `auto-lab` / `lab-verify` `protocol_dag.py` | `rule_parser.py` | `stepbot` `llm_protocol_intake.py` | `lab-hands` `protocol_dag.py` | `twinstep` `fuzzy_lean_ir.py` | `labbench-posttrain` `DEFAULTS_V1` | `labbench-posttrain` `fuzzy_lean_ir_env.py` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`overnight` / `O/N`** | `⟨28800, 43200, 50400, 64800⟩ s` (`8–18h`, 核 `12–14h`) | **点值 `57,600 s` (`16h`)** | `[43200, 57600] s`, 点值 `43,200 s` (`12h`) | **点值 `43,200 s` (`12h`)** | **点值 `43,200 s` (`12h`)** | `⟨28800, 43200, 50400, 64800⟩ s` | `[43200, 64800] s`, 点值 `57,600 s` (`16h`) | `⟨28800, 43200, 50400, 64800⟩ s` |
| **`roomTemp` / `RT`** | `⟨180, 210, 240, 270⟩` `0.1°C` (`18–27°C`, 核 `21–24°C`) | **点值 `25,000 m°C` (`25°C`)** | `[20, 25]°C`, 点值 `22°C` | **点值 `25.0°C`** | **点值 `22.0°C`** | `⟨180, 210, 240, 270⟩` `0.1°C` | `[20000, 25000] m°C`, 点值 `22°C` | `⟨180, 210, 240, 270⟩` `0.1°C` |
| **`on ice` / `ice bath`** | `⟨0, 0, 20, 40⟩` `0.1°C` (`0–4°C`, 核 `0–2°C`) | **点值 `4,000 m°C` (`4°C`)** | **点值 `0.0°C`** | **点值 `4.0°C`** | **点值 `4.0°C`** | 未内置 | `[0, 4000] m°C`, 点值 `4°C` | `⟨0, 0, 20, 40⟩` `0.1°C` |
| **`briefly`（严重冲突！）** | `brieflyWash`: `⟨10, 20, 45, 90⟩ s`<br>`brieflyDry`: `⟨180, 600, 900, 1200⟩ s`<br>`lab-rehearsal`/`lab-verify` 默认 `briefly` = `Wash (10–90s)` | 未拦截 | 未覆盖 | **Fail-closed 拒绝** | **Fail-closed 拒绝** | `⟨15, 30, 60, 120⟩ s` | **`[1, 30] s`, 点值 `10 s`** | **`briefly` = `⟨180, 600, 900, 1200⟩ s` (`3–20 min`!)** |
| **`immediately`** | `⟨0, 0, 5, 15⟩ s` | **点值 `0 s`** | 未覆盖 | 未覆盖 | 未覆盖 | 未覆盖 | 未覆盖 | `⟨0, 0, 5, 15⟩ s` |
| **`quickly`** | 仅 `labshift` 有：`⟨0, 5, 15, 30⟩ s` | 未覆盖 | 未覆盖 | 未覆盖 | 未覆盖 | 未覆盖 | 仅标 `tacit` hole | 未覆盖 |
| **`body37C`** | `⟨365, 368, 372, 375⟩` `0.1°C` (`36.5–37.5°C`) | 走数值 `37,000 m°C` | 数值 | 数值 | 数值 | `⟨365, 368, 372, 375⟩` `0.1°C` | `[36500, 37500] m°C`, 点值 `37°C` | `⟨365, 368, 372, 375⟩` `0.1°C` |
| **`CargoFragility` 剪切上限** | `robust=3000`, `protein=600`, `fragile=350 s⁻¹` | 无 | 无 | `stepbot` **多一档** `viscousGlycerol=900 s⁻¹` | 无（用 `850 s⁻¹` 笼统上限见 `intent_to_action.py`） | 同 `auto-lab` | 无 | 同 `auto-lab` |

> [!WARNING]
> **必须立即修掉的 6 处静默回退 / 假精度 Bug（均来自已拉取代码）**：
> 1. `auto-lab/autolab/protocol/fuzzy_lean_ir.py:1265` — `_parse_fuzzy_temperature()` 遇到无法识别的字符串（如 `"warm"`, `"reflux"`, `"lukewarm"`）**静默回退为 `roomTemp`**，会掩盖高温/低温安全风险。
> 2. `auto-lab/autolab/protocol/fuzzy_lean_ir.py:1362` — `_parse_fuzzy_duration()` 遇到无法识别的字符串（如 `"for a moment"`, `"until dissolved"`, `"several hours"`）**静默回退为 `brieflyWash` (`10–90 s`)**。
> 3. `auto-lab/autolab/protocol/fuzzy_lean_ir.py:1380` — `_parse_fuzzy_shear()` 遇到无法识别的字符串**静默回退为 `gently`**（可能误判剧烈搅拌为温和搅拌）。
> 4. `auto-lab/autolab/protocol/fuzzy_lean_ir.py:1313` — `m_asym` 正则将 `"as long as overnight"` 硬编码为 `57600 s`（与 `LEXICON["overnight"].suppHi = 64800` 不一致），且对非 `"overnight"` 的上限（如 `"as long as 4 h"`）**静默替换为 `core * 2`**，完全丢弃原文上限数字。
> 5. `auto-lab/autolab/llm_dag_parser.py:561,566,571` — 缺失体积且未命中 12 条 `VAGUE_QUANTITY_PATTERNS` 时（如 `"a few"`, `"enough buffer"`, `"top up"`, `"适量"`），**静默捏造 `100_000 nL` (`100 µL`) 或 `50_000 nL` (`50 µL`)**。
> 6. `auto-lab/autolab/protocol_dag.py:700` — `_canonical_op()` 对任何未识别动作动词**静默降级为 `"incubate"`**；且 `bioenvs/fuzzy_lean_ir_env.py:163` 把 `"briefly"` 无语境映射成 `brieflyDry` (`3–20 min`)，与 `lab-rehearsal`/`lab-verify` (`10–90 s`) 差了 **18 倍**。

### 2.2 四套现有 IR 的能力矩阵（为什么必须统一）

| 能力维度 | `FuzzyLabIR` ([fuzzy_lean_ir.py](../autolab/protocol/fuzzy_lean_ir.py) / [FuzzyIR.lean](../lean/AutoLabLean/FuzzyIR.lean)) | `ProtocolDAG` ([protocol_dag.py](../autolab/protocol_dag.py)) | `ProtoIR v0` ([protoir.py](../autolab/protoir.py) / [ProtoIR.lean](../lean/AutoLabLean/ProtoIR.lean)) | `AlignIR` ([labpt/align/ir.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/ir.py)) |
| :--- | :---: | :---: | :---: | :---: |
| 精确整数定点梯形模糊值 `⟨a,b,c,d⟩` + `α`-cut | ✅ (`nL`/`fmol`/`s`/`0.1°C`/`s⁻¹`) | ❌（标量折叠） | ❌（裸 `Nat`） | ⚠️（float 区间） |
| 语境化模糊交集 `q₁ ⊓ q₂` 与矛盾检测 | ✅ | ❌ | ❌ | ❌ |
| DAG 并行分支 + `RAW/WAR/WAW` + DBM `[min_lag, max_lag]` | ❌（线性步骤） | ✅（16 算子） | ❌（线性 9 微算子） | ❌（仅冲突函数） |
| 字符级源码跨度 `Span(lo, hi)` | ❌ | ❌ | ✅（`spansOrdered`） | ⚠️（仅展示） |
| 类型化空洞 `tacit / endpoint / judgment` | ⚠️（仅 `observeUntil`） | ❌（仅字符串标记） | ✅（Lean 检查） | ✅（含 `Provenance`） |
| 环境所有权 `expect` & `source` 防奖励作弊 | ❌ | ❌ | ✅（`faithful` + `expect`） | ✅（内容对齐） |
| 载荷剪切脆弱性 `CargoFragility` | ✅（3 档；`stepbot` 4 档） | ❌ | ❌ | ❌ |
| 全量量纲（质量/摩尔/浓度/pH/转速/离心力/计数） | ❌（仅体积/溶质/时间/温/剪） | ❌（仅体积/时间/温） | ❌ | ✅（10 维，无 pH/OD/气氛） |
| Lean 4 无损往返校验 + `0 sorry` 定理 | ✅（TSV/DSL） | ✅（TSV 丢字段） | ✅（**全字段无损**） | ❌ |
| 外部现象传感器守卫 `observeUntil` | ✅ | ❌ | ⚠️（`endpoint` hole） | ✅（`ENDPOINT_SENSORS`） |

---

## 三、湿实验与化学合成协议“模糊自然语言”最全清单（14 大类、165+ 项）

图例（现有覆盖状态）：
- **✅ 已模糊化**：已有 `FuzzyVal` 梯形区间及 Lean 校验
- **⚠️ 部分/冲突**：存在标量折叠、跨仓值冲突，或仅标记为 hole/正则拒止而无结构化语义
- **❌ 缺失**：现有所有 parser 均未覆盖或会静默丢弃/造数

---

### 类目 1：模糊时间与持续时间（Fuzzy Duration）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `overnight`, `O/N`, `o.n.` | 过夜、室温/4°C 过夜 | 习惯范围 `8–18h`（无精确小时） | ⚠️ 冲突 | **P0** | `FuzzyVal` (`~overnight`, `trap(28800, 43200, 50400, 64800)` `s`)，需标注 `unsealed` 蒸发风险 |
| `briefly` (wash/rinse/vortex/spin) | 简要清洗/短暂涡旋/瞬离 | **高度依赖动词语境**（离心 2–10s vs 洗脱 10–90s vs 干燥 3–20min） | ⚠️ 冲突 | **P0** | 上下文重载：`~briefly@wash` / `~briefly@vortex` / `~briefly@spin` / `~briefly@dry` |
| `briefly` (air-dry pellet) | 简要晾干、微干、吹干片刻 | 干燥蒸发 kinetics 慢（`3–20 min`），过干导致 DNA/蛋白难复溶 | ✅（仅 `WLP-103`） | **P0** | `~brieflyDry` (`trap(180, 600, 900, 1200) s`)，可与括号提示 `⊓` 交集 |
| `for a moment`, `momentarily`, `a second or two` | 静置片刻、稍候片刻、一两秒 | 非度量口语时长 | ❌（`stepbot` 仅拦截 `a few moments`） | **P1** | 动词依赖：`~moment@rest` (`trap(5, 15, 60, 180) s`) / `~moment@spin` (`trap(2, 3, 10, 15) s`) |
| `for a while`, `some time`, `a short while`, `awhile` | 一段时间、稍等一会儿、静置一会儿 | 开放无上界时长 | ⚠️ 标 `judgment`/拒止 | **P1** | `TypedHole(kind=judgment, dim=duration)`；有蒸发/降解风险时必须 Fail-Closed |
| `a minute or two`, `a couple of minutes`, `a few minutes`, `several minutes` | 一两分钟、几分钟、数分钟 | 模糊小整数基数 | ❌（仅 `a few`/`several` 标 hole） | **P1** | 基数先验：`a couple=trap(1.5,2,2,2.5)`, `a few=trap(2,3,5,7)`, `several=trap(3,4,8,12)` × 单位 |
| `a few hours`, `several hours`, `half a day`, `all day`, `extended period` | 数小时、半天、一整天、长时间 | 跨数量级蒸发与热降解尾风险 | ❌ | **P0** | `trap(7200, 10800, 18000, 28800) s` 等 + 强制检查封板与 `evapRate` |
| `~15 min`, `approx. 10 min`, `about 30 min`, `10 min or so`, `around 1 h`, `roughly 20 s` | 大约 15 分钟、10 分钟左右、约 1 小时、差不多 20 秒 | 语言对冲词/近似修饰 | ⚠️（`rule_parser` 丢弃 `about`/`~`） | **P1** | `FuzzyVal.with_tol(v, rel_tol=0.10–0.20, prov=hedge)`，而非 `crisp(v)` |
| `exactly 60 s`, `precisely 5 min`, `strictly 30 s` | 严格 60 秒、精确 5 分钟 | 硬定时约束（仅留仪器抖动误差） | ✅（`exactly` 已解析 ±3.3%） | **P1** | `FuzzyVal.with_tol(v, max(1, v//30), label="exact")` + `scheduler_slack = 0` |
| `10–15 min`, `2 to 3 h`, `5-10 s` | 10–15 分钟、2 至 3 小时 | 显式区间（未说明软/硬边界） | ⚠️（仅 `FuzzyLabIR` 加 25% 外垫） | **P1** | 显式核心 `[lo, hi]` + 软支撑垫（需区分 `inclusive_bound` vs `optimal_window`） |
| `at least 30 min`, `no less than 2 h`, `> 1 h` | 至少 30 分钟、不少于 2 小时 | 单侧下界（缺少上界！） | ⚠️（`AlignIR` 用 `inf`） | **P0** | `LowerBounded(min=1800, max=None)` → 对蒸发/降解检查必须挂接 `HumanConfirm` 或协议最大保持时间 |
| `up to 5 min`, `no more than 10 min`, `within 2 min`, `< 30 s` | 最多 5 分钟、不超过 10 分钟、2 分钟内 | 单侧上界（硬截止） | ⚠️（仅作 endpoint timeout 或 `max_lag_s`） | **P0** | `UpperBounded(lo=0, hard_max=300)`；作为 `hard_cutoff_s` 或 `max_lag_s` |
| `overnight or over the weekend`, `up to 72 h` | 过夜或跨周末、最长 72 小时 | 超长存储/老化区间 | ❌ | **P1** | `trap(28800, 50400, 172800, 259200) s` + 强制 `seal_required=true` & `cold_storage` |
| `periodically`, `occasionally`, `intermittently`, `every so often`, `every few minutes` | 定期、不时、偶尔、每隔几分钟 | 非确定性采样周期 | ❌ | **P2** | `PeriodicSchedule(interval=FuzzyVal, count=TypedHole)` |
| `continuously`, `throughout` | 持续、全程 | 并发约束（非串行等待） | ❌ | **P1** | `ConcurrentOverlay(scope=parent_block_span)`（如边搅拌边滴加） |
| `meanwhile`, `in parallel`, `simultaneously`, `at the same time` | 与此同时、并行地、同时 | 并发分支语义（影响调度与死体积） | ✅（`llm_dag_parser`） | **P1** | DAG `branch_id` 分叉 + Bernstein 并行共享源极值检查 |

---

### 类目 2：不对称容忍窗口与相对时间锚点（Asymmetric Invariance Windows & Relative Timing）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `30 min (as short as 5 min or as long as overnight)` | 30 分钟（最短 5 分钟，最长可过夜） | 名义值 + 极宽不对称化学不变窗口 | ⚠️（`m_asym` 硬编码 57600 且丢弃非 overnight 上限） | **P0** | `trap(suppLo, nom, nom, suppHi)`，**保留全部调度松弛 `slack = suppHi - suppLo`** |
| `may be stored for up to X at 4°C` / `stable for X` / `safe stopping point` | 可在 4°C 保存最长 X / 稳定暂停点 | 断点恢复与跨班次调度窗口 | ❌ | **P1** | `CheckpointNode(hold_temp=FuzzyVal, max_hold_s=X, resumable=true)` |
| `for at least X (or overnight)` | 至少 X（也可过夜） | 双模态可选时长 | ❌ | **P1** | `trap(X, X, 43200, 64800)` + `evap` & `seal` 检查 |
| `prior to`, `before X, do Y`, `X after Y`, `once Y completes` | 在 X 之前先 Y / Y 完成后再 X | 逆序语篇导致时序错乱 | ✅（`llm_dag_parser` + `lab-hands`） | **P0** | 拓扑重排 + `RAW/WAR` 依赖边 |
| `after the last step`, `from the previous run`, `subsequently`, `then` | 上一步之后、随后、然后 | 隐式锚点引用 | ⚠️（部分默认挂载 `last_well`） | **P1** | 显式 `anchor_step_id` 解析，歧义时降级 `TypedHole` |
| `until just before use`, `right before loading`, `immediately prior to assay` | 用前现配/上样前即刻 | 反向延迟上限（JIT 约束） | ❌ | **P0** | 反向 DBM 约束 `start(consumer) - end(producer) ≤ max_freshness_lag_s` |
| `allow to stand / equilibrate to RT (usually 15–30 min)` | 静置平衡至室温（通常 15–30 分钟） | 物理热平衡时间取决于容器热容，文本只给经验区间 | ❌ | **P1** | `ThermalEquilibrate(target=roomTemp, sensor=ir_probe?, fallback_win=trap(...))` |

---

### 类目 3：因果滞后、操作速度与急冷/淬灭期限（Causal Lag, Addition Rate & Quench Deadlines）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `immediately`, `at once`, `straight away`, `promptly`, `without delay` | 立即、马上、立刻、毫不延迟 | 放热/淬灭/显色终止的硬时延要求 | ⚠️（`protocol_dag` 误作 `0 s`） | **P0** | `FuzzyLag(~immediately = ⟨0,0,5,15⟩ s)` + `max_quench_lag_s`（需由反应动力学/安全上限给出） |
| `quickly`, `rapidly`, `swiftly`, `briskly` | 快速、迅速地 | 仅核满足 deadline、尾可能超时（`Π=1, N<1`） | ⚠️（仅 `labshift` 有） | **P0** | `FuzzyLag(~quickly = ⟨0,5,15,30⟩ s)`，触发 `α*` 收窄审计 |
| `dropwise`, `drop by drop`, `slowly add`, `add gradually` | 逐滴加入、慢慢滴加、缓慢加入 | 控温/防暴沸/防沉淀局部过浓的速率约束 | ⚠️（仅固定时间窗，缺 `μL/s` 流速与温升守卫） | **P0** | `Transfer(rate_nl_per_s=FuzzyVal, lag=dropwise, max_exotherm_c=...)` |
| `portionwise`, `in small portions`, `in batches`, `incrementally` | 分批加入、少量多次加入 | 未指定批次数与批间隔 | ❌ | **P0** | `PartitionedTransfer(chunks=TypedHole, inter_chunk_cool=...)` |
| `in a single portion`, `all at once`, `dump in`, `rapidly quench` | 一次性加入、全部倒入 | 瞬时放热或剪切冲击风险 | ❌ | **P0** | `Transfer(single_shot=true, exotherm_check=required)` |
| `aspirate/dispense slowly`, `gentle flow`, `low flow rate` | 慢吸慢打、低流速移液 | 气垫移液粘稠液体挂壁/剪切防损伤 | ❌（缺 `uL/s` 速率参数） | **P1** | `PipetteProfile(aspirate_rate_nl_s, dispense_rate_nl_s, delay_after_asp_s)` |
| `quench carefully`, `neutralize slowly` | 小心淬灭、缓慢中和 | 放热/产气安全操作，无最大温升或放气监控 | ❌ | **P0** | `ExothermicQuench(rate_cap, temp_guard_sensor, max_temp_c)` |
| `flash freeze`, `snap freeze` | 速冻、液氮速冻 | 极高冷却速率（`-80°C` / `-196°C` LN₂） | ❌ | **P1** | `ThermalStep(target=-196000..-80000 m°C, mode=snap_freeze, safety_cryo=true)` |
| `slowly cool`, `cool gradually`, `allow to cool to RT`, `ramp down` | 缓慢降温、自然冷却至室温 | 未指定冷却速率 `°C/min`（影响结晶/退火） | ❌ | **P1** | `ThermalRamp(rate_mc_per_s=FuzzyVal, target=FuzzyVal)` |
| `pre-warm`, `pre-heat`, `pre-chill`, `pre-cool` | 预热、预冷 | 目标温度隐式继承后继步骤 | ❌ | **P1** | 前置热状态节点，温度从下游消费者回传或挂 `TypedHole` |

---

### 类目 4：模糊温度与热力学条件（Temperature & Thermal State）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `RT`, `r.t.`, `room temp`, `room temperature`, `ambient`, `benchtop` | 室温、常温、实验台温度 | 随季节/HVAC 波动（`18–27°C`，核 `21–24°C`） | ⚠️ 跨仓值冲突（`22` vs `25` vs `18–27°C`） | **P0** | `~roomTemp = trap(180, 210, 240, 270)` `0.1°C`；**消歧 `RT` ≠ `RT-PCR` / `reverse transcriptase`!** |
| `on ice`, `ice bath`, `ice-cooled`, `ice-cold`, `chilled` | 冰上、冰浴、冰冷、预冷 | 冰水浴 `0°C` vs 置于碎冰上样品 `2–4°C` | ⚠️ 跨仓冲突（`0°C` vs `4°C` vs `0–4°C`） | **P0** | `~onIce = trap(0, 0, 20, 40)` `0.1°C`（区分容器 `ice_bath` `0°C` 与样品 `on_ice` `0–4°C`） |
| `cold room`, `refrigerated`, `fridge`, `in the refrigerator` | 冷库、冷藏室、冰箱 | 标准 `4°C`，实际波动 `2–8°C` | ✅（`FuzzyLabIR`） | **P1** | `~coldRoom = trap(20, 35, 50, 80)` `0.1°C` |
| `dry ice`, `dry ice/acetone`, `dry ice/EtOH` | 干冰、干冰丙酮浴、干冰乙醇浴 | `-78.5°C`（无浴液传热系数不同） | ⚠️（仅 `rule_parser` 点值 `-78.5°C`） | **P1** | `~dryIce = trap(-800, -790, -780, -760)` `0.1°C` |
| `freezer`, `-20 freezer`, `deep freeze`, `ultra-low`, `-80` | 普通冷冻室、超低温冰箱 | `-20°C` (`-25..-15°C`) / `-80°C` (`-85..-70°C`) | ❌ | **P1** | `~freezer20 = trap(-250,-220,-180,-150)` / `~ultraLow80 = trap(-860,-820,-780,-700)` |
| `physiological temp`, `body temperature`, `37°C incubator` | 体温、生理温度、37度培养箱 | `36.5–37.5°C` | ✅（`~body37C`） | **P1** | `~body37C = trap(365, 368, 372, 375)` `0.1°C` |
| `warm`, `lukewarm`, `tepid`, `hand-warm`, `slightly warmed`, `gently heat` | 温热、微热、略微加热、温和加热 | 语义区间极宽（`30–50°C`） | ❌（**目前会静默变 `roomTemp`!**） | **P0** | `~warm = trap(300, 350, 420, 500)` `0.1°C` + 酶/蛋白变性阈值检查 |
| `hot`, `near boiling`, `simmer`, `boil`, `boiling`, `heat shock` | 热、近沸、微沸、煮沸、热激 | 沸点随溶剂/海拔变化；热激通常 `42°C`（微生物） | ⚠️（仅 `protocol_dag` 点值 `100°C`） | **P0** | 按溶剂表查 `bp(solvent)`；`heat_shock` 依赖物种；强制 `sealed`/`condenser` 联锁 |
| `reflux`, `at reflux`, `gentle reflux` | 回流、微回流 | 温度等于**当前溶剂沸点**，非固定 `100°C`！ | ⚠️（`protocol_dag` 错设为 `100°C`） | **P0** | `RefluxTemp(solvent)` → `bp(THF)=66°C`, `bp(EtOH)=78.4°C`, `bp(H2O)=100°C` |
| `elevated temperature`, `mild heating`, `moderate heat`, `low heat` | 升温、温和升温、中温加热 | 无绝对刻度 | ❌ | **P0** | `TypedHole(kind=judgment, dim=temperature)` → Fail-Closed（绝不默认 `roomTemp`） |
| `ambient humidity`, `dry atmosphere`, `humidified`, `5% CO2` | 环境湿度、干燥环境、加湿、CO₂ 培养 | 决定蒸发速率 `evapNlPerHour` 与细胞 pH | ❌ | **P1** | `EnvAtmosphere(rh_pct=FuzzyVal, co2_pct=FuzzyVal)` |

---

### 类目 5：模糊体积、质量与无量纲量词（Volume / Mass / Unquantified Quantifiers）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `a splash (of)`, `splashes of` | 一点/少许/泼入少量 | 典型无量纲陷阱 | ✅（Fail-Closed 拒止） | **P0** | `TypedHole(judgment, dim=volume)` → **ABSTAIN**（禁止编造数字） |
| `a pinch (of)`, `a dash (of)`, `a dab`, `a scoop`, `a spatula tip` | 一撮、一丁点、一刮匙尖 | 固体质量无量纲 | ⚠️（`scoop`/`spatula tip`/`dab` 未拦截） | **P0** | `TypedHole(judgment, dim=mass)` → **ABSTAIN** |
| `a drop`, `a drop or two`, `a few drops`, `several drops`, `1-2 drops` | 一滴、一两滴、几滴、数滴 | 滴体积随溶剂表面张力与滴管口径变化（`20–50 µL`） | ⚠️（`1-2 drops` / `a drop` 漏检） | **P0** | 默认 `ABSTAIN`；仅当注明 `calibrated_dropper(drop_nl)` 时转 `count * drop_nl ± tol` |
| `a bit of`, `a little (bit) of`, `small amount`, `tiny amount`, `minimal amount`, `trace amount` | 少量、微量、极少量、一点点 | 相对容器尺度无定义 | ⚠️（`small/minimal/trace` 未覆盖） | **P0** | `TypedHole(judgment, dim=volume|mass)` → **ABSTAIN** |
| `some <reagent>`, `plenty of`, `generous amount`, `liberal amount`, `excess`, `large excess`, `slight excess` | 一些某试剂、足量、大量、过量、略微过量 | `excess` 在化学合成里常隐含 `1.1–3.0 eq` | ⚠️（`some` 词表仅 13 种试剂，漏检 `media/lysate/acetone` 等；`excess` 漏检） | **P0** | `some/generous` → **ABSTAIN**；`slight excess` → `stoich_eq(trap(1.05,1.1,1.2,1.5))`（需有基准限制试剂） |
| `enough to cover`, `sufficient to submerge`, `just enough`, `barely cover`, `enough to wet` | 足以浸没、刚好覆盖、足够润湿 | 依赖容器几何尺寸（皿面积/凝胶体积） | ❌ | **P0** | `GeometryDerivedVol(vessel, rule="cover_depth >= h_min")`；缺几何参数时 **ABSTAIN** |
| `equal volume`, `1 volume`, `0.5 volumes`, `2x vol`, `same amount`, `v/v`, `1:1` | 等体积、1 倍体积、半倍体积、同量 | 相对当前孔/管实时体积 `V(well, t)` | ❌（`rule_parser` 识别 `vol` 却无值） | **P0** | `RelativeVol(ref=well_id_at_step, mult=FuzzyVal)` — 在编译期由抽象状态区间传播计算 |
| `half`, `a third`, `most of`, `remaining`, `all of the`, `entire supernatant`, `as much as possible` | 一半、三分之一、大部分、剩余全部、尽可能多 | 相对状态量或物理死体积上限 | ❌ | **P0** | `RelativeFraction(well, frac)`；`remaining/most of` → `max(0, V_cur - deadVol)` + `HumanConfirm` |
| `~50 µL`, `about 100 uL`, `approx. 1 mL`, `roughly 2 mg` | 约 50 µL、大约 1 mL、差不多 2 mg | 标称值 ± 容差 | ⚠️（`fuzzy_lean_ir` 未解析 `~`/`approx`） | **P1** | `FuzzyVal.with_tol(v, rel_tol)` + 硬件 `±pipTolNl` 叠加 |
| `half-well`, `full well`, `dead volume`, `residual` | 半孔、满孔、死体积、残余液 | 依赖耗材型号 | ❌ | **P1** | 绑定 `labware_catalog[slot].cap_vol_nl` / `dead_vol_nl` |
| `catalytic amount`, `cat.`, `sub-stoichiometric`, `a couple of equivalents` | 催化量、亚化学计量、几个当量 | 合成习惯（`cat.` 常为 `1–10 mol%`） | ❌ | **P1** | `StoichEq(trap(0.01,0.02,0.05,0.10))` + 强制 `HumanConfirm` |
| `a few`, `several`, `numerous`, `multiple` (replicates/washes/wells) | 几次、多次、若干孔/重复 | 未量化循环/计数 | ⚠️（仅 `align` 标 `judgment`） | **P0** | `TypedHole(judgment, dim=count)`，禁止擅自 unroll 成 `3x` |

---

### 类目 6：补足体积、浓度、稀释与滴定表述（Make-Up Volume, Concentration, Titration & pH）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `q.s.`, `q.s. ad`, `bring up to`, `top up to`, `make up to`, `fill to mark`, `adjust volume to` | 定容至、补足至、加至刻度、补水至终体积 | 需要反解 `V_add = V_target - ΣV_present`（且有摩尔体积收缩误差） | ⚠️（仅 `q.s.` 被拒止） | **P0** | `MakeUpToVol(well, target_vol=FuzzyVal, solvent=...)`（校验 `ΣV_present ≤ target_vol` 及非理想收缩） |
| `adjust pH to ~7.4`, `neutralize`, `acidify`, `basify`, `make slightly acidic/basic` | 调 pH 至约 7.4、中和、酸化、碱化、调至微酸/微碱 | 闭环滴定过程（体积与缓冲容量未知） | ❌ | **P0** | `ObserveUntil(phenom="pH_in_range", sensor="ph_probe", target=FuzzyVal, reagent=acid/base, max_vol_cap=...)` |
| `to taste`, `as needed`, `as required`, `if necessary` | 酌情、按需、视情况添加 | 完全依赖操作者判断 | ✅（`judgment` / 拒止） | **P0** | `TypedHole(kind=judgment)` → **ABSTAIN** |
| `dilute appropriately`, `suitable dilution`, `working concentration`, `standard concentration`, `1:100` | 适当稀释、工作浓度、标准浓度、1 比 100 | 缺少稀释比或 `1:100` 歧义（`1+100=101` 还是总 `100`？） | ❌ | **P0** | 强制显式区分 `serial_ratio("1:N_total")` vs `part_ratio("1+N_parts")`；无比率则 **ABSTAIN** |
| `5% EtOH`, `1% BSA`, `saturated NaCl` (`brine`), `conc. HCl`, `glacial AcOH` | 5% 乙醇、1% BSA、饱和食盐水、浓盐酸、冰醋酸 | `w/v` vs `v/v` vs `w/w` 歧义；`conc.` 依赖试剂商业规格 | ⚠️（`rule_parser`/`units.py` 合并 `%`） | **P0** | 保留 `basis: "w/v" | "v/v" | "w/w" | "unspecified"`；未指定且影响密度/摩尔数时标 `Hole` |
| `add solvent until dissolved`, `minimum amount of hot solvent` | 加溶剂至完全溶解、最少量热溶剂 | 未知溶解度闭环滴加 | ❌ | **P0** | `TitrateUntil(phenom="no_visible_solid", sensor="turbidity_or_camera", max_vol=cap)` |
| `freshly prepared`, `made fresh`, `newly diluted` | 现配现用、新鲜配制 | 试剂保质期/降解时间约束 | ❌ | **P1** | `ReagentPrecondition(max_age_s=FuzzyVal)` |
| `0.5x`, `2x`, `10x`（缓冲液倍数）vs `3x`（重复次数）vs `3000xg`（离心力） | 2× 缓冲液 vs 洗 3 次 vs 3000×g | 同形异义符 `x` / `×` | ⚠️（`rule_parser` 有处理，`llm_dag_parser` 易混淆） | **P1** | 句法消歧：`ConcFold(2.0)` vs `RepeatCount(3)` vs `CentrifugalRCF(3000)` |

---

### 类目 7：混合、剪切力、震荡与脆弱载荷（Mixing, Agitation, Shear Rate & Cargo Fragility）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `gently mix`, `mix gently`, `gentle agitation`, `gentle swirling`, `rock gently` | 轻轻混匀、轻柔摇匀、温和混匀 | 低剪切率（需低于 gDNA/细胞裂解阈值） | ✅（`~gently = 40–240 s⁻¹`） | **P0** | `Agitate(mode, shear=~gently, strokes=FuzzyVal)` + `CargoFragility` 校验 |
| `mix well`, `mix thoroughly`, `thorough mixing`, `homogenize` | 充分混匀、彻底混匀、匀浆 | 均质化目标（取决于粘度与孔径） | ✅（`~mixWell = 180–750 s⁻¹`） | **P1** | `Agitate(shear=~mixWell, strokes≥min_homog(viscosity))` |
| `vigorously`, `vortex vigorously`, `harsh`, `shake hard`, `high speed` | 剧烈涡旋、用力震荡、高速混匀 | 高剪切破坏 gDNA / 细胞 / 蛋白复合体 | ✅（`~vigorously = 800–2500 s⁻¹`） | **P0** | `Agitate(shear=~vigorously)`；遇到 `fragileGenomicOrCell` (`≤350`) / `proteinComplex` (`≤600`) **拒绝** |
| `invert gently`, `by inversion`, `invert 5-6 times`, `end-over-end` | 轻柔颠倒混匀、颠倒 5–6 次、翻转混匀 | 手工动作，难以直接下发给单移液器 | ⚠️（仅 `align` 标 `tacit`；缺次数或硬件映射） | **P1** | `ManualOrArmMix(primitive="invert", shear=~gently, reps=FuzzyVal)` |
| `flick the tube`, `tap the tube`, `finger vortex`, `gentle tapping` | 轻弹管壁、轻敲管底、弹匀 | 高度默会动作，机器臂通常无等价执行器 | ⚠️（仅 `TACIT_TERMS` 有 `flicking`） | **P1** | `TypedHole(tacit, primitive="tube_flick", equiv_robot_op="low_shear_mix_or_human")` |
| `swirl`, `orbital shake`, `nutator`, `rocking platform`, `rotator` | 轻旋、轨道摇床、翘板摇床、旋转仪 | 摇速（`rpm`）与轨道半径未知 | ⚠️（`swirl` 标 `tacit`） | **P1** | `Agitate(device=shaker|rocker|rotator, speed_rpm=FuzzyVal, orbit_mm=...)` |
| `pipette up and down`, `triturate`, `resuspend by pipetting`, `wide-bore tip` | 上下吹打混匀、重悬、使用宽口吸头 | 吸头口径/吹打体积/次数/防气泡均隐含 | ⚠️（`pipette up and down` 标 `tacit`，`wide-bore` 缺耗材约束） | **P0** | `PipetteMix(tip_bore="wide"|"standard", vol=..., strokes=..., avoid_bubbles=true)` |
| `avoid bubbles`, `do not vortex`, `do not foam`, `no foaming`, `avoid aeration` | 避免产生气泡、禁止涡旋、防起泡 | 负向安全约束（决定最大速度与停顿位置） | ❌ | **P0** | **否定约束谓词** `Forbid(op=vortex) ∧ MaxDispenseShear ∧ SubSurfaceTip` |
| `mix until homogeneous`, `resuspend completely`, `vortex until pellet disappears` | 混匀至均一、完全重悬、涡旋至沉淀消失 | 现象学终点（非固定次数/时间） | ⚠️（仅正则抓 `until`） | **P0** | `ObserveUntil(phenom="homogeneous_suspension", sensor="optical_camera|turbidity", hard_cutoff_s=...)` |
| `low/medium/high speed` (shaker/stirrer/centrifuge) | 低速/中速/高速搅拌或摇晃 | 设备型号强相关 | ❌ | **P1** | `DeviceRelativeSpeed(level="low"|"med"|"high", model=...)`；无校准表则标 `Hole` |
| `gently stir`, `vigorous stirring`, `magnetic stir bar` | 温和搅拌、剧烈搅拌、磁子搅拌 | 搅拌 rpm 与液面涡旋/飞溅相关 | ❌ | **P1** | `Stir(rpm=FuzzyVal, shear_approx=..., sealed_check=...)` |
| `mix by gentle tapping` / `do not pipette vigorously` (粘稠 `80% glycerol`) | 粘稠甘油避免快速吸打 | 雷诺数/毛细吸空/挂壁风险（Stratum 3 流体） | ⚠️（仅 `stepbot` 有 `viscousGlycerol=900 s⁻¹`） | **P0** | `CargoFragility` 统一扩为 4 档（并入 `viscousGlycerol=900`）+ 压力传感 QC |

---

### 类目 8：离心与分离表述（Centrifugation, Pellet & Phase Separation）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `quick spin`, `pulse spin`, `short spin`, `spin down`, `brief spin`, `mini-fuge` | 瞬离、短离、短暂离心甩液、掌上离心机甩一下 | `rpm` vs `×g`、时长、温度、是否需平衡管均缺失 | ❌（`align` 仅映射到 `centrifuge`） | **P1** | `Centrifuge(speed=trap(500,1000,2000,4000)xg, dur=trap(2,5,10,15)s, balance_required=true)` |
| `max speed`, `top speed`, `full speed`, `highest setting` | 最大转速、全速离心 | **取决于离心机/转子型号**（微型离心机 13,000–21,000 ×g vs 台式 4,000 ×g） | ❌ | **P0** | `DeviceLimit("max_rcf", rotor_id)`；未指定转子则 **ABSTAIN** |
| `rpm` vs `rcf` / `×g` / bare `g` | 转/分钟 vs 相对离心力 vs 裸写 `1000g` | 缺转子半径无法换算 `rpm ↔ ×g`；裸 `g` 与克混淆 | ⚠️（`rule_parser` 有上下文消歧） | **P0** | **类型系统严禁 `rpm` 与 `xg` 直接比较**（对齐 `units.py`） |
| `separate phases`, `collect upper/lower/organic/aqueous phase`, `avoid rag layer` | 分液、取上层有机相/下层水相、避开乳化层 | 密度反转（如 DCM 在下层、EtOAc 在上层）+ 多相界面不可形式化 | ❌ | **P0** | `ObserveUntil(phenom="phase_boundary_clear", sensor="interface_camera|conductivity")` + `TargetPhase(density_checked)` |
| `aspirate supernatant carefully`, `do not disturb the pellet`, `leave a little liquid above pellet` | 小心吸除上清、切勿吸到沉淀、沉淀上方保留少量液体 | 3D 液面/沉淀高度（Z-offset）与流速限制 | ❌ | **P0** | `AspirateAbovePellet(z_clearance_mm=FuzzyVal, rate_cap, retain_vol_nl=FuzzyVal)` + `sensor="cLLD|vision"` |
| `drain thoroughly`, `blot dry`, `pat dry`, `shake off excess`, `decant`, `pour off` | 彻底沥干、印干/吸干、甩干余液、倾倒上清 | 残液量高度依赖手法（引入系统稀释误差） | ❌ | **P1** | `RemoveLiquid(residual_vol_nl=FuzzyVal, method=tacit_hole)` |
| `filter until dry`, `suction dry`, `vacuum dry` | 抽滤至干、真空干燥 | 终点判断 + 过干风险 | ⚠️（仅 `until dry`） | **P1** | `ObserveUntil(phenom="mass_or_pressure_stable", sensor="balance|vacuum_gauge")` |

---

### 类目 9：开放世界现象学终点守卫（Phenomenological Stopping Conditions / `observe_until`）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `until protein bands appear (2–3 min)` (`WLP-106`) | 显色至蛋白条带出现（2–3 分钟） | 视觉最优对比度（非开环定时器） | ✅（`gel_tray_camera_rgb`） | **P0** | `ObserveUntil(phenom="band_contrast_opt", sensor="gel_tray_camera_rgb", win=..., cutoff=...)` |
| `until OD600 reaches 0.6–0.8`, `mid-log`, `early-log`, `stationary phase` | 培养至 OD600 达 0.6–0.8、对数中期、平台期 | 生物生长速率随机波动 | ⚠️（仅 `OD600` 已接，`mid-log` 等未覆盖） | **P0** | `ObserveUntil(phenom="od600_range", sensor="od600_turbidity_probe", target=[0.6,0.8])` |
| `until clear`, `until transparent`, `until clarified`, `until lysate appears clear` | 至澄清、至透明、至裂解液变清 | 浊度视觉阈值 | ⚠️（`ENDPOINT_SENSORS`: `turbidity_below_threshold`） | **P0** | `ObserveUntil(sensor="turbidity_probe|camera_transmission", cutoff_s=...)` |
| `until completely dissolved`, `until no solid remains` | 至完全溶解、至无不溶固体 | 溶解动力学受粒径/搅拌影响 | ⚠️（`ENDPOINT_SENSORS`: `no_visible_solid`） | **P0** | `ObserveUntil(sensor="optical_solid_detector|raman", cutoff_s=...)` |
| `until color changes`, `until pale yellow / blue / colorless`, `until stops bubbling` | 至变色、至淡黄/蓝色/褪色、至停止冒泡 | 色度/气体演化反应终点 | ⚠️（`absorbance_change`；冒泡/pH/TLC 缺失） | **P0** | `ObserveUntil(sensor="rgb_colorimeter|gas_flow|pressure", ...)` |
| `until reaction is complete (TLC / LC-MS)` | 监测至反应完全（TLC/LC-MS） | 依赖离线/在线分析仪器 | ❌ | **P0** | `ObserveUntil(sensor="lcms|tlc_reader|inline_ir", human_watchpoint_if_offline=true)` |
| `until ~80% confluent`, `sub-confluent`, `over-confluent` | 生长至约 80% 汇合度、亚汇合 | 细胞形态成像终点 | ⚠️（`confluence_fraction`） | **P0** | `ObserveUntil(sensor="brightfield_microscope_seg", target=trap(70,75,85,90)%)` |
| `until dry`, `until constant weight`, `until no solvent drips` | 干燥至恒重、至无溶剂滴落 | 质量变化率 `< ε` | ⚠️（`mass_stable`） | **P1** | `ObserveUntil(sensor="analytical_balance", delta_m_threshold=...)` |
| `until bubbles subside / foam clears`, `until gel solidifies / sets` | 至气泡消退、至凝胶凝固 | 流变/光学状态转变 | ❌ | **P1** | `ObserveUntil(sensor="camera|viscosity_probe", hard_cutoff_s=...)` |
| `until it looks right / ready`, `until optimal`, `as deemed complete` | 看着合适为止、达到最佳状态 | 纯主观不可测终点 | ⚠️（`judgment` / 拒止） | **P0** | **强制 `HumanConfirm` 阻塞**（无自动化传感器可代替） |
| `until boiling`, `until precipitate forms / settles`, `until pellet is visible` | 至沸腾、至析出沉淀/沉降、至沉淀可见 | 相变/成核观察 | ⚠️（`boil`/`pellet` 在 `ENDPOINT_SENSORS`） | **P1** | `ObserveUntil(sensor="temp_probe|nephelometer|camera")` |

---

### 类目 10：默会手工操作与空间/液面技巧（Tacit Manual Skills & Spatial/Meniscus Cues）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `carefully`, `with care`, `gently handle`, `delicately` | 小心地、谨慎操作、轻拿轻放 | 泛化风险警示（未说明怕污染、怕剪切还是怕溅出） | ⚠️（`TACIT_TERMS`） | **P1** | `TypedHole(tacit)` + 绑定上下文约束（如 `sterile` / `low_shear` / `slosh_cap`） |
| `slowly pour down the side wall`, `add against the wall`, `touch off tip` | 沿管壁缓慢流下、贴壁加液、挂壁蹭滴 | 精确 3D 工具轨迹与液面接触技巧 | ❌ | **P1** | `DispenseGeometry(mode="side_wall"|"touch_off"|"subsurface", z_offset_mm=...)` |
| `avoid touching the tip to anything`, `aseptic technique`, `sterile handling` | 避免吸头碰壁、无菌操作 | 跨越离散“pick/drop”之外的 3D 碰撞与气流无菌 | ❌ | **P0** | `HygieneEnvelope(aseptic_zone=bsc, collision_margin_mm=...)` |
| `pre-wet the tip`, `wash tip before aspirating`, `change tips between samples` | 润洗吸头、样本间更换吸头 | 部分隐含于经验，SOP 常略写或仅说一次 | ⚠️（仅 `lab-rehearsal` 检污染） | **P0** | `TipPolicy(pre_wet=reps, change="per_source"|"per_well"|"never")` |
| `reverse pipetting`（高粘/易起泡溶液） | 反向移液法 | 隐式过吸吹排体积（改变源孔死体积需求！） | ❌ | **P1** | `PipetteTechnique(mode="reverse", over_asp_nl=...)` |
| `firmly cap`, `tightly seal`, `finger-tight`, `hand-tight`, `seal well` | 拧紧管盖、牢牢封膜、手拧紧 | 扭矩/气密性阈值缺失（`≥80°C` 渗漏风险） | ⚠️（仅 `firmly` 在 `TACIT_TERMS`） | **P0** | `SealOp(torque_nm=FuzzyVal, vapor_tight_verified=sensor?)` |
| `just below the meniscus`, `just above the surface`, `bottom of well` | 液面正下方、刚好高于液面、贴近孔底 | 实时 Z 高度依赖液面追踪 | ❌ | **P1** | `ZRef(anchor="meniscus"|"well_bottom", offset_mm=FuzzyVal)` + `cLLD` |
| `evenly spread`, `distribute uniformly`, `coat entire surface` | 均匀涂布、均匀覆盖整个表面 | 表面润湿与接触角（物理难以离散化） | ❌ | **P2** | `TypedHole(tacit)` → 机械臂涂布原语或 `HumanWatchpoint` |

---

### 类目 11：条件分支、操作者判断与对冲词（Operator Judgment, Conditionals & Hedging Qualifiers）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `if cloudy, filter`, `if precipitate persists, warm`, `if needed, centrifuge` | 若浑浊则过滤、若仍有沉淀则加热、必要时离心 | **运行时条件分支**（DAG 需表达 `BranchNode`） | ⚠️（`if needed` 标 `judgment`，无控制流节点） | **P0** | `CondBranch(pred=SensorGuard, then_steps=[...], else_steps=[...])` |
| `optionally`, `can be skipped`, `alternatively`, `or use X instead` | 可选、可跳过、或者改用 X | 协议变体与设备代换 | ❌ | **P1** | `OptionalBlock` / `ChoiceNode(alt_a, alt_b)` |
| `approximately`, `approx.`, `roughly`, `circa`, `ca.`, `~`, `about`, `around`, `or so`, `±` | 大约、近似、约摸、左右、上下 | 不确定性修饰符 | ⚠️（未统一并入 `FuzzyVal`） | **P1** | 统一前缀算子：`approx(x) → tol(x ± default_rel_tol(dim))` |
| `eyeball`, `judging by eye`, `in your judgment`, `at operator's discretion` | 目测、凭经验判断、由操作者决定 | 无客观可验证判据 | ⚠️（`eyeball` 在 `JUDGMENT_TERMS`） | **P0** | `TypedHole(judgment, requires_human=true)` |
| `depending on sample/cell line/yield`, `scale accordingly`, `adjust proportionally` | 视样本/细胞系/产量而定、按比例放大 | 依赖未绑定外部参数 | ❌ | **P0** | `ParametricRef(symbol, domain)` — 未实例化前阻塞编译 |
| `note: this step is critical`, `work quickly here`, `do not skip` | 注意：此步关键、此处务必快速 | 隐式优先级与硬时延权重 | ❌ | **P1** | `CriticalityTag(level="hard", propagate_to_scheduler=true)` |
| `repeat if necessary`, `repeat until clean`, `wash once or twice` | 必要时重复、洗至干净、洗一两次 | **无界循环** vs 模糊循环次数 | ❌ | **P0** | `BoundedRetryLoop(cond=SensorGuard, max_iters=N)`（绝不允许无上界 `while`） |

---

### 类目 12：环境、气氛、避光与试剂状态（Atmosphere, Light, Freshness, Sterility & State）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `in the dark`, `protect from light`, `wrap in foil`, `cover with aluminum foil` | 避光、避光反应、锡箔纸包裹 | 光敏试剂（荧光染料/银染/光催化）无遮光 interlock | ❌ | **P1** | `EnvConstraint(light="dark", hardware_cover="opaque_lid|foil")` |
| `under nitrogen`, `under argon`, `inert atmosphere`, `degas`, `sparge`, `air-free`, `glovebox` | 氮气保护、氩气保护、惰性气氛、除氧/鼓泡、无水无氧、手套箱 | 氧敏/水敏反应无气体状态字段 | ❌ | **P0** | `AtmosphereGuard(gas="N2"|"Ar", o2_ppm_max=..., degas_method=...)` |
| `in a fume hood`, `in biosafety cabinet (BSC)`, `well-ventilated`, `biohazard` | 通风橱中、生物安全柜内、注意生物危害 | 安全区域与通风联锁缺失 | ❌ | **P0** | `SafetyZone(required="fume_hood"|"bsc_l2"|"glovebox")` |
| `completely dry`, `anhydrous`, `oven-dried glassware`, `flame-dried` | 无水、烘干、火焰干燥 | 痕量水导致格氏/有机锂爆燃或淬灭 | ❌ | **P0** | `DrynessSpec(h2o_ppm_max=..., prep="oven_dry"|"flame_dry")` |
| `sterile`, `RNase-free`, `DNase-free`, `pyrogen-free`, `autoclaved`, `endotoxin-free` | 无菌、无 RNase、无内毒素、高压灭菌 | **Stratum 3** — 不可仅靠离散提示词证明，需耗材证明+NTC/RIN | ⚠️（见 `WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md`） | **P0** | `ConsumableCertReq + EmpiricalOracle(RIN≥8.0, NTC)` |
| `thawed completely`, `no ice crystals`, `thaw on ice`, `avoid freeze-thaw cycles` | 完全融化、无冰晶、冰上解冻、避免反复冻融 | 冻融历史状态与温度上限 | ⚠️（仅 `frozen: bool`） | **P1** | `FreezeThawBudget(max_cycles=N, thaw_temp=~onIce)` + `ObserveUntil(no_ice_crystals)` |
| `discard old`, `equilibrate to RT before opening`, `let condensation evaporate` | 开盖前回温、防冷凝水 | 冷凝水稀释/污染敏感试剂 | ❌ | **P1** | `PreOpenEquilibrate(target=~roomTemp, dry_lid_check=true)` |

---

### 类目 13：语篇结构、指代、隐式循环与乱序因果（Discourse, Coreference, Implicit Loops & Retroactive Order）
| 英文典型表达 | 中文典型表达 | 模糊根源 | 现状 | 风险 | 目标 IR 表示 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| `it`, `the mixture`, `the solution`, `this tube`, `the reaction`, `the supernatant`, `the same tip` | 它、混合液、该管、上述溶液、同一吸头 | 跨句共指消解失败会造成错孔/错管（wrong-target） | ❌（`llm_dag_parser` 粗糙 fallback `last_well`） | **P0** | 显式 SSA 版本号 `vessel_id@v_k` + 歧义指代必抛 `CoreferenceHole` |
| `repeat steps 2–4`, `do the same for remaining wells`, `for each sample`, `in triplicate` | 重复第 2–4 步、其余孔同法处理、三复孔 | 宏展开/隐式循环/未指明是否换吸头 | ⚠️（仅 `Nx wash`） | **P0** | `BoundedLoop(range=..., per_iter_tip_policy=explicit)` |
| `each well of row A`, `columns 1–6`, `remaining plate`, `controls` | A 行每孔、第 1–6 列、其余孔、对照孔 | 孔板范围与 `control` 语义未绑定 | ⚠️（`A1-A8` 已支持，语义角色未支持） | **P1** | `WellSetExpr` + `RoleTag(sample|neg_ctrl|pos_ctrl|blank)` |
| `skip if using kit X`, `per manufacturer's instructions`, `see Appendix / Table 1`, `as described previously` | 参照说明书、见附录/表 1、同前法 | **外部欠规范引用（悬空依赖）** | ❌ | **P0** | `ExternalRefHole(uri/citation, unresolved=true)` → **ABSTAIN**（绝不允许编造步骤） |
| `using a pipette`, `with a fresh buffer`, `wash` (without specifying reagent/vol/reps) | 用移液器操作、冲洗（未写洗什么/多少/几次） | 必选槽位省略 | ⚠️（`protocol_dag` 检缺 volume，但不检缺 reagent/reps） | **P0** | Schema 必填槽校验，缺失槽直接转 `MissingSlotHole` |
| 双语混合 / OCR 错别字 / 符号歧义（`uL/µL/μL`, `1,5 mL` 欧陆小数点, `100 C` vs `100°C`, `oC`, `l` vs `1`） | `微升/μL/ul`、`1,5 mL`、`100度`、`离心机转数` | 编码与地区格式歧义 | ⚠️（`rule_parser` 已处理逗号小数与 `oC`；**中文单位与动作动词完全未支持！**） | **P1** | 多语种/规范化 Lexer（统一支持中英文单位与全角符号） |

---

### 类目 14：不可形式化的连续介质与开放生物系统（Stratum 3 Empirical Oracles）
对齐 [WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md](../docs/WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md)：以下自然语言要求**原则上不能“编译”为 Lean 布尔标志或静态数值**，只能编译为**强制湿实验对照 + 实测证书（`EmpiricalReadoutCertificate`）**：

| 协议自然语言表达 | 为什么无法编译为静态 IR / Lean 证明 | 必须编译出的 IR 节点 |
| :--- | :--- | :--- |
| `ensure cells remain viable` / `gentle lysis` | 细胞膜脂状态与剪切凋亡无封闭公理 | `EmpiricalOracle(assay="trypan_blue|calcein_am", controls=["vehicle","lysis_pos"], reps≥2)` |
| `keep RNase-free` / `prevent RNA degradation` | 痕量核酸酶不可被离散 tip 追踪观测 | `EmpiricalOracle(assay="RIN>=8.0", controls=["NTC","spike_in"])` |
| `verify enzyme stays active` / `preserve folding` | 界面变性与辅因子氧化不可推导 | `EmpiricalOracle(assay="kinetics_curve", controls=["heat_inactivated_neg"])` |
| `dispense 80% glycerol accurately` | 自由液面润湿/挂壁属于 3D 多相 N-S 流体 | `EmpiricalOracle(assay="pressure_trace+gravimetric_qc")` |
| `transfer cleanly in 384/1536-well plate` | 低邦德数 `Bo < 5` 毛细弯月面钉扎 | `EmpiricalOracle(assay="cLLD+spin_down_verify")` |
| `separate emulsion cleanly` | 液液乳化聚并与中间乳化层动力学 | `EmpiricalOracle(assay="phase_boundary_imaging")` |
| `pure product / full conversion` | 化学计量守恒 ≠ 转化率与多晶型纯度 | `EmpiricalOracle(assay="LCMS|1H-NMR|Raman", precursor_identifiability=true)` |

---

## 四、如何把模糊自然语言“编译”为统一结构化 IR（`ProtoIR v1`）

### 4.1 核心原则：把“模糊”作为**一等公民类型**，消灭过早去模糊化（Premature Defuzzification）

> 不要把 `"轻轻混匀，室温静置片刻"` 硬翻译成 `mix(reps=5); wait(30)`。  
> 而要翻译成**保留来源跨度、不确定度包络、语境交集、类型化空洞、传感器义务与认识论分层**的 **`ProtoIR v1`**，再由 Lean 4 决定：**直接安全执行 / `α*` 自动收窄 / 插入封板修复 / 挂传感器守卫 / 交由人工确认 / 安全弃权（ABSTAIN）**。

### 4.2 统一 `ProtoIR v1` 的 6 阶段编译器流水线

```mermaid
flowchart TD
    IN["多源输入<br/>中英文自然语言 SOP · WLP · XDL · Opentrons · CSV/ELN · LabDSL"]
    S0["Stage 0: 词法与跨度锚定 (Lexer & Span Table)<br/>生成不可篡改 source_items + UTF-8 字符 Span(lo, hi)<br/>处理中英文同义/OCR/欧陆小数/单位同形消歧(RT vs RT-PCR, 100g vs 100xg)"]
    S1["Stage 1: 4-Way 认识论分流器<br/>(Quantifiable / ContextualFuzzy / Phenomenological / Unquantifiable-or-Stratum3)"]
    S2["Stage 2: 统一词表与语境化模糊交集 (fuzzy-lexicon/v1)<br/>构造 FuzzyVal⟨a,b,c,d⟩ · 括号提示 Meet (q1 ⊓ q2)<br/>检测空交集矛盾 · 附加 Provenance 血缘 · 禁止未知词静默回退"]
    S3["Stage 3: 语篇重排与 ProtocolDAG + DBM 构建<br/>共指消解(vessel@v_k) · 逆序 before/after 重排 · 有界循环展开<br/>RAW/WAR/WAW 依赖边 · 并发 branch_id · [min_lag, max_lag] 差分约束"]
    S4["Stage 4: Lean 4 Π/N 四值校验与 α* 搜索<br/>0-cut 支持集 vs 1-cut 核心集 · fmol 溶质守恒 · 剪切脆弱性 · 封板/冻融联锁<br/>环境所有权 faithful + expect · 传感器能力矩阵匹配"]
    S5["Stage 5: 分层降级与执行产物生成"]

    IN --> S0 --> S1 --> S2 --> S3 --> S4 --> S5
    S4 -- "反例 (CEGAR ≤ 3轮)" --> S2

    S5 --> O1["NECESSARILY_SAFE (N=1)<br/>→ CertifiedHalIR + 保留调度松弛 slack_s"]
    S5 --> O2["CORE_SAFE_NEEDS_NARROWING (Π=1, N<1)<br/>→ 自动封板(优先) 或 二分搜索 α* 收窄至安全包络"]
    S5 --> O3["EPISTEMIC_SENSOR_REQUIRED<br/>→ halSensorGuardedWait + hardCutoffS / 绑定 EmpiricalOracle"]
    S5 --> O4["ABSTAIN / HUMAN_CONFIRM<br/>→ 缺传感器/未量化词(a splash)/悬空引用/Stratum 3"]
    S5 --> O5["NECESSARILY_UNSAFE (Π=0)<br/>→ 拒绝下发 + 精确物理反例"]
```

### 4.3 统一 `ProtoIR v1` 数据模型（融合四套现有 IR 的优势）

#### Python 规范骨架（设计目标）
```python
@dataclass(frozen=True)
class FuzzyVal:
    """精确整数定点梯形模糊数（杜绝 IEEE-754 浮点漂移）"""
    supp_lo: int        # α = 0‰   支持集下界
    core_lo: int        # α = 1000‰ 核心下界
    core_hi: int        # α = 1000‰ 核心上界
    supp_hi: int        # α = 0‰   支持集上界
    unit: Literal["nL", "fmol", "mg", "mM", "mg/mL", "%_wv", "%_vv",
                  "x", "s", "deciC", "s^-1", "rpm", "xg", "pH_milli", "count", "ratio_pm"]
    lexicon_key: str | None = None    # 如 "fuzzy-lexicon/v1:briefly@dry"
    derived_from: tuple[str, ...] = () # 如 ("meet", "~brieflyDry", "hint:10-15min")

@dataclass(frozen=True)
class BoundExpr:
    """支持显式单侧界、相对引用与几何推导"""
    kind: Literal["fuzzy", "lower_bounded", "upper_bounded", "relative_vol",
                  "makeup_to_vol", "device_limit", "stoich_eq", "hole"]
    fuzzy: FuzzyVal | None = None
    ref_symbol: str | None = None     # 如 "well:plate_A1@v3" 或 "rotor:FA-45-24-11:max_rcf"
    multiplier: FuzzyVal | None = None
    hard_limit: int | None = None     # 例如 quench max_lag_s / degradation hard_cutoff_s

@dataclass(frozen=True)
class Provenance:
    """任何非原文直出数值必须携带恰好一条合法血缘（对齐 labpt/align/holes.py）"""
    kind: Literal["source_literal", "lexicon_entry", "contextual_meet",
                  "sensor_obligation", "empirical_oracle", "human_confirm"]
    ref: str                          # 如 "fuzzy-lexicon/v1@sha256:..."
    span: tuple[int, int]             # 字符偏移 (lo, hi)

@dataclass(frozen=True)
class TypedHole:
    kind: Literal["tacit", "endpoint", "judgment", "missing_slot",
                  "coreference", "external_ref", "contradiction", "stratum3_oracle"]
    raw_text: str
    span: tuple[int, int]
    dimension: str | None             # "volume" | "duration" | "temperature" | "shear" | ...
    sensor_obligation: str | None     # endpoint 必填
    timeout_s: int | None             # 0 或 None ⇒ 必须 human_confirm
    controls: tuple[str, ...] = ()    # stratum3 必填对照，如 ("NTC", "spike_in")

@dataclass(frozen=True)
class IRStepNode:
    step_id: int
    op: str                           # 统一 20+ 算子（含 observe_until, cond_branch, makeup_vol, reflux, separate_phase）
    branch_id: str                    # 并发分支 ID（来自 ProtocolDAG）
    resource: str                     # 由 canonicalResource(op) 强制推导，禁止模型自填
    src_span: tuple[int, int]         # 来自 ProtoIR v0，强制有序且落在原文内
    reads: tuple[str, ...]            # SSA 版本化资源，如 ("plate:A1@v2",)
    writes: tuple[str, ...]           # 如 ("plate:A1@v3",)
    params: dict[str, BoundExpr]      # volume, duration, temp, shear, strokes, rate, pH...
    negative_constraints: tuple[str, ...]  # 如 ("forbid_vortex", "avoid_bubbles", "dark", "inert_N2")
    holes: tuple[TypedHole, ...]      # 绝不静默丢弃！
    provenance: tuple[Provenance, ...]
    cargo_fragility: Literal["robustBuffer", "viscousGlycerol", "proteinComplex", "fragileGenomicOrCell"]
    hygiene: dict[str, bool]          # needs_tip, needs_open_cap, needs_sealed, must_be_thawed, aseptic

@dataclass(frozen=True)
class ProtoIRv1:
    schema_version: Literal["protoir/v1"]
    lexicon_version: str              # 如 "fuzzy-lexicon/v1"
    source_text_sha256: str
    wells: tuple[FuzzyWellSpec, ...]
    nodes: tuple[IRStepNode, ...]
    edges: tuple[FuzzyTemporalEdge, ...]   # hazard(RAW/WAR/WAW) + min_lag: FuzzyVal + max_lag: FuzzyVal | None
    rank_map: dict[int, int]          # 无环拓扑秩证明
    env_source: tuple[SourceItem, ...]     # 环境独立解析，防奖励作弊
    env_expect: tuple[ExpectEnvelope, ...] # 环境仿真预期终态区间（体积 + 溶质 fmol + 样本存在）
```

#### Lean 4 内核关键升级点（基于现有 `ProtoIR.lean` + `FuzzyIR.lean`）
1. 将 `ProtoIR.lean` 的裸 `Nat`（`vol`, `tempC`, `secs`）升级为 `FuzzyVal`（定点 `Int` 梯形）。
2. 新增 `Op.observeUntil`、`Op.condBranch`、`Op.makeUpToVol`、`Op.separatePhase`、`Op.manualTacit`，以及 `HoleKind` 扩展至 8 类。
3. 新增 `NegativeConstraint` 与 `CargoFragility` 4 档枚举（统一并入 `stepbot` 的 `viscousGlycerol = 900 s⁻¹`）。
4. 保留 `ProtoIR v0` 的**全字段无损往返校验（`IR -> Lean -> render -> IR`）**及 4 大核心定理（`check_nonempty`, `check_resources`, `check_faithful`, `check_expect`），并与 `FuzzyIR.lean` 的 `alphaCut_antitone`、`movedSoluteInterval_sound`、`undischarged_phenomenon_blocks_compilation`、`findMinSafeAlphaPermille_sound` 合并为统一 `check_v1`。

### 4.4 编译决策矩阵（遇到任意模糊短语该怎么编译？）

| 模糊短语类别 | 判定规则 | 编译产物 | 校验与执行行为 |
| :--- | :--- | :--- | :--- |
| **A. 精确数值 / 显式区间** (`50 µL`, `10–15 min`, `exactly 60 s`) | 单位无歧义、值有限 | `FuzzyVal.with_tol(v, hw_tol)` 或 `trap(lo-pad, lo, hi, hi+pad)` | 进 Lean `0`-cut 验证，叠加硬件 `±pipTolNl` |
| **B. 受控词表模糊词** (`~overnight`, `~roomTemp`, `~onIce`, `~gently`, `~briefly@wash`) | 命中 `fuzzy-lexicon/v1` 且动词/溶剂语境唯一 | `FuzzyVal` 梯形 + `Provenance(lexicon_entry)` | 完整保留支撑集；若遇 `Π=1, N<1` 则优先**自动封板**或二分搜 **`α*`** |
| **C. 词汇 + 括号提示复合** (`briefly (10–15 min)`, `30 min (5 min to overnight)`) | 同跨度同时出现词表项与数字提示 | `FuzzyVal.meet_or_contradict(prior, hint)` | 空交集直接判 **`CONTRADICTION`（SOP 内在矛盾）**；非空交集保留精化后梯形与调度松弛 |
| **D. 相对/公式推导量** (`equal volume`, `q.s. to 200 µL`, `reflux`, `max speed`) | 引用实时孔体积、溶剂沸点或转子上限 | `RelativeVol` / `MakeUpToVol` / `RefluxTemp` / `DeviceLimit` | 绑定环境上下文后求解区间；若上下文缺失 → 转 `missing_slot` 空洞并阻塞 |
| **E. 开放现象学终点** (`until clear`, `until OD600=0.6–0.8`, `until bands appear`) | 命中 `until`/`observe`/`monitor` 且可传感 | `ObserveUntil(sensor_id, window_s, hard_cutoff_s)` | 传感器在位 → `halSensorGuardedWait`；不在位 → `EPISTEMIC_SENSOR_REQUIRED` |
| **F. 默会技能 / 负向安全约束** (`by inversion`, `flick`, `wide-bore`, `avoid bubbles`, `in the dark`) | 非数量但影响物理过程 | `TypedHole(tacit)` + `NegativeConstraint` + `TipPolicy` | 映射到机械臂原语/设备参数；无对应原语时挂 `human_watchpoint` |
| **G. 无量纲量词 / 主观判断 / 悬空引用** (`a splash`, `some`, `as needed`, `looks right`, `see kit manual`) | 无界且无权威先验，或未知动词/未知温度词 | `TypedHole(judgment | external_ref | missing_slot)` | **Fail-Closed `ABSTAIN`**，严禁编造默认数值（禁止回退到 `100 µL`/`roomTemp`/`brieflyWash`） |
| **H. Stratum 3 生物/多相系统** (`viable`, `RNase-free`, `80% glycerol`, `emulsion`) | 开放世界不可演绎 | `EmpiricalOracle(assay, controls, thresholds)` | 强制绑定阳性/阴性对照与实测 QC 证书 |

### 4.5 五个端到端“模糊自然语言 → `ProtoIR v1`”编译实例

#### 实例 1：中文常见指令 — `“将样品轻轻混匀，室温静置片刻，随后瞬离至上清澄清”`
- `轻轻混匀` → `Agitate(shear=~gently⟨40,80,160,240⟩ s⁻¹, strokes=trap(3,4,6,8))` + `Provenance(lexicon_entry)`（待核验 `cargo_fragility`）
- `室温` → `temp=~roomTemp⟨180,210,240,270⟩ deciC`（**不塌缩成 22°C 或 25°C**）
- `静置片刻` → **关键分流**：`片刻` 无数字边界，不静默回退 `10–90 s`！生成 `duration=BoundExpr(hole)` + `TypedHole(kind=judgment, raw="片刻", dim="duration")`（或挂接 `fuzzy-lexicon/v1:moment@rest` 假设并标明 `assumed=true` + 需确认）
- `瞬离` → `Centrifuge(speed=trap(500,1000,2000,4000)xg, dur=trap(2,5,10,15)s, balance_required=true)` + `hygiene.needs_sealed=true`
- `至上清澄清` → `ObserveUntil(phenom="supernatant_clear", sensor="turbidity_below_threshold", window=trap(2,5,15,60)s, hard_cutoff_s=300)`（若工作站无光学/浊度传感器 → 触发 `EPISTEMIC_SENSOR_REQUIRED`）

#### 实例 2：`WLP-106` 不对称容忍窗口 + 现象守卫
> *"Incubate gel in Stain Working Solution for 30 min (as short as 5 min or as long as overnight). Immediately add developer and incubate until protein bands appear (2–3 min)."*
- 孵育时长 → `trap(300, 1800, 1800, 64800; "30min[5m..overnight]")`（修正当前 `m_asym` 中 `57600` 与 `64800` 的不一致），向 `labshift` DBM 调度器导出 **64,500 s 松弛**（或若显式标注 `up to 16h` 则按 `57,600 s` `meet` 后得 `57,300 s`）
- `Immediately` → `FuzzyLag(~immediately = ⟨0,0,5,15⟩ s)` + `max_quench_lag_s=20`（若为 `Quickly = ⟨0,5,15,30⟩ s` 对 `20 s` deadline → `CORE_SAFE_NEEDS_NARROWING`）
- `until protein bands appear (2–3 min)` → `ObserveUntil(sensor="gel_tray_camera_rgb", win=trap(90,120,180,180), hard_cutoff_s=180)`

#### 实例 3：`WLP-103` 语境交集 `⊓` + 脆弱载荷剪切拒止
> *"Dry fragile gDNA pellet briefly (10–15 min) at RT. Resuspend by vortexing vigorously."*
- `briefly (10–15 min)`（动词 `Dry`）→ `~brieflyDry⟨180,600,900,1200⟩ ⊓ trap(600,600,900,900)` = `⟨600,600,900,900⟩ s`（若原文误写 `briefly (24 h)` → `meet = none` → 静态报 `CONTRADICTION`！）
- `gDNA` → 推断 `cargo_fragility = .fragileGenomicOrCell` (`maxShear = 350 s⁻¹`)
- `vortexing vigorously` → `shear = ~vigorously⟨800,1200,1800,2500⟩ s⁻¹` → 上界 `2500 > 350` → Lean 判 **`NECESSARILY_UNSAFE` (`SHEAR_FRAGILITY_EXCEEDED`)**，并在修复建议中提出切换 `~gently` + `wide-bore tip`

#### 实例 4：未量纲陷阱与化学滴定
> *"Add a splash of HCl to adjust pH to ~7.0."*
- `a splash of HCl` → `TypedHole(kind=judgment, raw="a splash", dim="volume")` + **Fail-Closed `ABSTAIN`**（拒绝给 `HCl` 捏造 `50 µL`/`100 µL`！）
- `adjust pH to ~7.0` → 即使后续补足为 `dilute HCl`, 仍生成 `ObserveUntil(phenom="pH_in_range", sensor="ph_probe", target=trap(6800,6900,7100,7200) pH_milli, max_titrant_vol=cap)`；缺 `ph_probe` 则阻塞自动化下发

#### 实例 5：未封口 `96`-孔板 `37°C overnight` 的尾风险检测与自动修复
> *"Incubate 45 µL reaction mixture in unsealed 96-well plate overnight at 37°C (deadVol=20 µL, evap=1.5 µL/h)."*
- `1`-cut 核（`12–14 h`）：蒸发 `18–21 µL`，余液 `24–27 µL ≥ 20 µL`（**假安全！**）
- `0`-cut 支持集（`8–18 h`）：`18 h` 蒸发 `27 µL`，余液 `18 µL < 20 µL`（**干孔风险！**）
- `ProtoIR v1` 判定 → **`CORE_SAFE_NEEDS_NARROWING`（`α* = 334‰`, `N = 0.666`）**，并对比 `lab-rehearsal` 的 `autoSealOrNarrow`：**优先插入 `.sealWell`** 恢复完整 `0`-cut 支持集并保住全部调度松弛（若 `sealable = false`，则退而执行 `α*` 收窄）

### 4.6 唯一权威词表（Single Source of Truth）与防漂移方案

建立单一 JSON/TOML 词表 `catalog/fuzzy_lexicon_v1.json`（带语义版本号 `fuzzy-lexicon/v1` 和 `sha256`），由代码生成器同步派生：
- `lean/AutoLabLean/LexiconGenerated.lean`
- `autolab/protocol/lexicon_generated.py`
- 供 `lab-rehearsal` / `lab-verify` / `twinstep` / `labshift` / `stepbot` / `lab-hands` / `labbench-posttrain` 全部只读引用，并用 CI 校验禁止手写硬编码 `"overnight": 43200` / `"RT": 25000` / `"briefly": ...`！

词表设计三条铁律：
1. **上下文键化**：多义词必须带动词/对象限定符（`briefly@wash`, `briefly@dry`, `briefly@vortex`, `briefly@spin`），禁止无限定全局 `"briefly"`。
2. **显式区分两层**：`source_grounded`（原文直出） vs `lexicon_assumed`（词表区间），任何点值 defuzzification 只能在 **Stage 5 HAL Lowering** 发生，且必须保留 `Provenance`。
3. **Fail-Closed 默认策略**：未命中词表的任何温度/时长/剪切/体积/动作词**一律生成 `TypedHole`**，永不静默回退到 `roomTemp` / `brieflyWash` / `gently` / `100 uL` / `incubate`。

### 4.7 对抗幻觉与假精度的 5 条训练/评测红线

结合刚拉取的 `labbench-posttrain` `#90`（`FUZZY_LEAN_IR_RLVR.md`）与 `#94`（`PROTOCOL_ALIGNMENT_RESULTS.md`）：
1. **惩罚过早精确化**：保持 `premature_crisp_collapse_strictly_lower_reward` 机制——诚实保留 `~overnight` / `TypedHole` 的得分必须严格高于瞎猜 `crisp(43200)` 伪装安全。
2. **环境所有权（Environment-Owned Ground Truth）**：`source_items`、`expect` 与 `resource` 必须由编译器环境独立构造（对齐 `ProtoIR v0`），绝不从 LLM 候选输出回读。
3. **内容对齐而非偏移对齐**：检查阶段禁止轻信候选 IR 自报的 `span`（对齐 `labpt/align/ir.py`），同时校验跨度单调性与全文本覆盖率。
4. **量纲隔离**：`rpm` ≠ `xg`，`w/v %` ≠ `v/v %`，`1:100 total` ≠ `1+100 parts`，`deciC` / `mCel` 全生态统一到一个单位（建议 `mCel`）。
5. **Stratum 3 零布尔幻觉**：不允许用 `cellViable : Bool` / `isSterile : Bool` 充当形式化定理输入，必须指向 `EmpiricalOracle` 与湿实验对照记录。

---

## 五、建议落地路线图

| 阶段 | 优先级 | 具体行动 | 验收标准 |
| :--- | :---: | :--- | :--- |
| **Phase 1：止血与唯一词表** | **P0** | 1. 抽出 `catalog/fuzzy_lexicon_v1.json`，消除 `overnight`/`RT`/`on ice`/`briefly` 跨仓冲突（尤其是 `fuzzy_lean_ir_env.py` `briefly=3–20min` vs `10–90s` vs `1–30s`）。<br>2. 修掉 `fuzzy_lean_ir.py` 4 处静默回退（`L1265/L1313/L1362/L1380`）和 `llm_dag_parser.py` 缺体积造 `100µL/50µL`、`protocol_dag.py` 未知 op 变 `incubate`。 | 跨仓一致性测试 100% 通过；未知模糊词 100% 转 `TypedHole` / `ABSTAIN`。 |
| **Phase 2：IR 统一 (`ProtoIR v1`)** | **P0** | 将 `ProtoIR v0`（`Span` + `Hole` + `expect`/`source` + 无损 Lean 往返）与 `FuzzyLabIR`（梯形 `FuzzyVal` + `observeUntil` + `fmol` + `α*`）及 `ProtocolDAG`（并发 DAG + DBM）合为一棵 AST，补充 `makeUpToVol`、`reflux`、`separatePhase`、`negative_constraints` 与 `CargoFragility` 4 档。 | 35 条 Opentrons reference + `WLP-103/106` + 中英文模糊测试集全部通过 `IR -> Lean -> render -> IR` 往返与 `0 sorry` 检查。 |
| **Phase 3：补齐缺失类目词法器** | **P1** | 补全中文协议 Lexer、单侧界（`at least`/`up to`）、相对体积（`equal volume`/`remaining`）、否定约束（`do not vortex`/`avoid bubbles`）、环境条件（`dark`/`N2`/`fume hood`）、共指 `vessel@v_k` 与 `CondBranch`。 | 用 14 类清单构建对抗评测集（含 165+ 类样本），召回率与误报率纳入 CI。 |
| **Phase 4：对齐级联与 RLVR 闭环** | **P2** | 将 `labbench-posttrain` `#94` 的 `src/labpt/align/`（`Qwen3-0.6B` 达 `94.2%` 均准、`8.2k tok/s`）升级对接 `ProtoIR v1` schema 与 `fuzzy-lexicon/v1`，把 `Try-Again@5` 扩为覆盖全部 8 类 `TypedHole`。 | 消除 `FuzzyLabIR` 与 `AlignIR` 两套模型接口；在 S2-hard 上降低幻觉与过早精确化率。 |

---

### 核心参考文件索引
- `auto-lab`: [PROTOIR_V0.md](../docs/PROTOIR_V0.md), [protoir.py](../autolab/protoir.py), [ProtoIR.lean](../lean/AutoLabLean/ProtoIR.lean), [FuzzyIR.lean](../lean/AutoLabLean/FuzzyIR.lean), [ProtocolDSL.lean](../lean/AutoLabLean/ProtocolDSL.lean), [fuzzy_lean_ir.py](../autolab/protocol/fuzzy_lean_ir.py), [protocol_dag.py](../autolab/protocol_dag.py), [llm_dag_parser.py](../autolab/llm_dag_parser.py), [rule_parser.py](../autolab/protocol/rule_parser.py), [WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md](../docs/WHAT_CAN_AND_CANNOT_BE_FORMALIZED_IN_LEAN.md)
- `labbench-posttrain`: [defaults.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/defaults.py), [holes.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/holes.py), [spans.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/spans.py), [units.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/units.py), [ir.py](https://github.com/yaniguan/labbench-posttrain/blob/main/src/labpt/align/ir.py), [PROTOCOL_ALIGNMENT_RESULTS.md](https://github.com/yaniguan/labbench-posttrain/blob/main/docs/PROTOCOL_ALIGNMENT_RESULTS.md), [FUZZY_LEAN_IR_RLVR.md](https://github.com/yaniguan/labbench-posttrain/blob/main/docs/FUZZY_LEAN_IR_RLVR.md)
- 子仓专项 IR 文档：`lab-rehearsal` [FUZZY_REHEARSAL_IR.md](https://github.com/yaniguan/lab-rehearsal/blob/main/docs/FUZZY_REHEARSAL_IR.md), `lab-verify` [FUZZY_PROTOCOL_DAG_IR.md](https://github.com/yaniguan/lab-verify/blob/main/docs/FUZZY_PROTOCOL_DAG_IR.md), `labshift` [LEAN_FUZZY_SCHEDULE_IR.md](https://github.com/yaniguan/labshift/blob/main/docs/LEAN_FUZZY_SCHEDULE_IR.md), `stepbot` [LEAN_FUZZY_LIQUID_IR.md](https://github.com/yaniguan/stepbot/blob/main/docs/LEAN_FUZZY_LIQUID_IR.md), `twinstep` [LEAN_FUZZY_TWIN_IR.md](https://github.com/yaniguan/twinstep/blob/main/docs/LEAN_FUZZY_TWIN_IR.md), `labfill` [LEAN_FUZZY_DILUTION_IR.md](https://github.com/yaniguan/labfill/blob/main/docs/LEAN_FUZZY_DILUTION_IR.md), `lab-hands` [BIMANUAL_PROTOCOL_DAG.md](https://github.com/yaniguan/lab-hands/blob/main/docs/BIMANUAL_PROTOCOL_DAG.md)

---

## 六、本 PR 已落地状态（Implementation Status）

- **Single Source of Truth**: `catalog/fuzzy_lexicon_v1.json` (`fuzzy-lexicon/v1`, SHA-256 `6a59611f547f`) + `scripts/generate_fuzzy_lexicon.py` (`--check` enforced in CI) generating `autolab/protocol/lexicon_generated.py` and `lean/AutoLabLean/LexiconGenerated.lean` (0 axioms).
- **Silent Fallback & Drift Fixes**:
  - `autolab/protocol/fuzzy_lean_ir.py`: `LEXICON`/`EXTENDED_LEXICON` backed by generated module; added `parse_fuzzy_temperature_strict`, `parse_fuzzy_duration_strict`, `parse_fuzzy_shear_strict`; unqualified `"briefly"` returns `None`; fixed `m_asym` (`overnight.supp_hi = 64800`, parses real non-overnight upper bound); disambiguated `RT` vs `RT-PCR`.
  - `autolab/protocol_dag.py`: expanded EN + ZH `VAGUE_QUANTITY_PATTERNS`; `_canonical_op` no longer coerces unknown ops to `"incubate"`.
  - `autolab/llm_dag_parser.py`: missing volumes on explicit liquid transfer verbs emit `vague_quantity="missing_volume"` instead of fabricating `100_000`/`50_000 nL`.
  - Companion PR in `yaniguan/labbench-posttrain`: aligned `"briefly"` in `bioenvs/fuzzy_lean_ir_env.py` from `180..1200 s` (`brieflyDry`) to `10..90 s` (`brieflyWash`).
- **`ProtoIR v1`**: `autolab/protoir_v1.py`, `lean/AutoLabLean/ProtoIRv1.lean`, and `tests/test_protoir_v1.py` (unified `Span`, `envSourceIds`, 4-tier `CargoFragilityV1`, 8-kind `HoleKindV1`, 6-kind `ProvenanceKindV1`, 8-kind `NegativeConstraintV1`, `FuzzyVal` trapezoids, `acyclicRanksV1`, EN+ZH compiler, live Lean 4 `renderV1` round-trip, and 6 kernel-checked soundness theorems with 0 `sorry` and standard axioms only).
- **Lean Reflection Audit Snapshot**: Updated `results/autolab_15repo_lean_reflection_audit.json` (`18` hub files, `83` theorems, `40` `#guard` witnesses, `zero_sorry_verified = true`).
