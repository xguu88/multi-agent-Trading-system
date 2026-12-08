# Multi-Agent E-commerce System Architecture

本文描述当前源码中的应用链路、库存一致性模块和隔离控制面，不是生产部署认证报告。中文说明中的 Runtime、Deployment、Approval 等名称均指下述实际模块；不存在的集群控制器或部署能力不作推定。

# 1. Scope and Evidence

当前系统有三条需要严格区分的工程边界：

| 边界 | 实现入口 | 当前含义 |
|---|---|---|
| 应用请求链路 | `main.py`、`routers/`、`orchestrator/`、`agents/` | FastAPI、Supervisor/LangGraph、Agent、MCP、业务 Service |
| 库存一致性隔离模块 | Outbox Repository/Worker、Redis v2、Rebuild、ReadPolicy | 可由测试或显式调用方组合，不能据此认为已切换生产库存链路 |
| Rollout 模拟控制面 | `inventory_rollout_*`、Deployment Adapter、Runtime Reconciler | 临时 SQLite 上验证配置、审批、模拟执行与审计；不是部署平台 |

主要证据包括当前源码以及 [Stage 1](ORDER_INVENTORY_STAGE1_MIGRATION_REPORT.md)、[Stage 2](SCHEMA_ORDER_STAGE2_OUTBOX_PRODUCER_REPORT.md)、[Stage 3](SCHEMA_INVENTORY_REDIS_V2_REPORT.md)、[Stage 4.3](ORDER_INVENTORY_STAGE43_PROTOCOL_VALIDATION_REPORT.md)、[Stage 4.15](ORDER_INVENTORY_STAGE415_DEPLOYMENT_REPORT.md)、[Stage 4.16](STAGE416_RUNTIME_RECONCILIATION_REPORT.md) 报告。本文优先以源码区分“存在实现”“显式注入”“默认调用”和“尚未接入”。

# 2. Application Architecture

普通推荐与 Graph 推荐是两个入口，不能描述成每次请求都先执行 Supervisor、再执行 LangGraph：

```text
FastAPI + validated principal + RecommendationRequest
  ├─ /api/v1/recommend       → SupervisorOrchestrator.recommend
  └─ /api/v1/recommend/graph → compiled LangGraph
       ↓
  RecommendationMemory.prepare
       ↓
  UserProfile + Product recall（并行）
       ↓
  同一候选集合的 rerank + inventory（并行）
       ↓
  库存允许集合与排序结果交集 → 最终商品 → MarketingCopy
       ↓
  汇总校验 + RecommendationMemory.complete → RecommendationResponse
```

Graph 还存在 `purchase_decision` 与条件 `order` 节点；是否进入订单节点由其请求条件决定，并非每次推荐都会下单。正式订单入口位于 `routers/orders.py`，通过 OrderAgent 调用 MCP 订单工具，而不是 API 直接扣减数据库。

职责划分：

- **Supervisor / LangGraph**：组织并行阶段、依赖和结果汇总；LangGraph `PipelineState` 是工作流状态，不等于跨轮记忆。
- **Agent**：画像、召回/排序、库存资格判断、文案或订单任务；不能通过排序绕过价格、类目和库存硬约束。
- **MCP**：工具协议与通信。`services/mcp_client.py` 的持久连接/Session 复用是传输生命周期优化，不是用户记忆。
- **Business Service**：查询、事务、存储与明确降级；LLM 不直接拥有库存事实或订单提交权限。

证据：[Supervisor](orchestrator/supervisor.py)、[Graph](orchestrator/graph.py)、[汇总校验](services/recommendation_validation.py)、[MCP Server](mcp_server/server.py)。

# 3. Data Authority and Business Boundaries

| 数据 | 权威来源与用途 | 不应作出的推论 |
|---|---|---|
| 商品、库存、订单、receipt | SQLite / SQLAlchemy；订单以 SQLite 条件扣减决定 | Redis 正库存不证明订单必定成功 |
| Redis v1 库存 | `inventory:{product_id}` 数字缓存；旧运行链路仍存在 | 未带版本的缓存不具有 v2 乱序保护 |
| Redis v2 库存 | `inventory:v2:{product_id}` JSON 快照，包含 stock/version | 版本化缓存不等于与 SQLite 强一致 |
| 会话与行为记忆 | `MemoryStore`、`RecommendationMemory`；按用户/会话读取 | MCP Session 或商品向量索引不是用户记忆 |
| 商品知识检索 | `hybrid_retrieval.py`、`product_vector_service.py` | RAG 检索得分不能替代价格/库存资格检查 |
| Rollout Config / Runtime / audit | 私有 `RolloutControlBase` 的隔离 SQLite 表 | Config 提交不意味着真实节点已应用 |

I-02/I-03/I-04/I-05 已有完整 Query、结构化会话预算、完整行为计数与载荷校验边界。`PersistentFeatureStore` 不再发布无消费者的派生 Redis 快照；不能把旧设计图中的缓存 SET 当成当前实现。I-06 的公共结果契约也不能解释成任意内部 Agent 字段都应公开。

身份入口已有 [opaque Bearer 验证](services/authentication.py)，通过运维配置的凭据摘要、有效期及角色绑定可信主体。它不是完整登录/外部 IdP 平台；控制面模拟中的 actor/environment 标签也不是生产 IAM 授权凭据。

# 4. Order Transaction, Outbox and Redis v2

## 4.1 SQLite transaction

`OrderService.create_order()` 当前已按 Stage 2 改为 SQLite 提交成功即形成订单成功事实：

```text
Schema / migration prerequisite
  → BEGIN IMMEDIATE
  → 查询 (user_id, idempotency_key) receipt + 校验请求指纹
  → 已有同指纹 receipt：回放，不重复执行
  → 新请求：未提交的初始 FAILED receipt
  → 保存点内校验商品、条件扣减 stock、version + 1
  → 写入 SUCCESS order、PENDING Outbox、SUCCESS receipt
  → COMMIT 确认后返回 SUCCESS
```

库存、版本、订单、receipt 和 Outbox 在一个外层 SQLite 事务提交。确定性拒绝保留 FAILED receipt；提交结果无法确认时返回 UNKNOWN，不能猜测失败后重复扣减。该服务不等待 Redis ACK，也不在提交后隐式执行 best-effort Redis SET。旧已保存的失败 receipt 不自动升级。

## 4.2 两套 Outbox Schema 尚未统一

这是当前实施边界，不应省略：

- Stage 1/2：`models/inventory_outbox.py` 注册到业务 Base；状态为 **PENDING / LEASED / DELIVERED / DEAD**。
- Stage 4.1/4.2：`models/inventory_outbox_stage41.py` 使用独立 `IsolatedOutboxBase`；状态为 **PENDING / PROCESSING / DELIVERED / FAILED / DEAD**。
- Repository/Worker 使用后者，不能直接连接前者并宣称生产 Outbox 已消费。当前没有获验证的两套状态兼容迁移或默认消费者接入。

隔离 Repository 的 `claim_batch()` 在 SQLite 写事务中领取到期 PENDING/FAILED 事件，增加 attempt_count，生成 lease_token/lease_until。完成或失败更新必须匹配有效租约；过期旧 owner 不得确认成功。租约恢复由 `recover_stuck_processing()` 显式执行。

Worker `run_once()` 恢复过期租约、领取有界批次、调用 Redis v2，再更新事件；不修改库存事实、不生成版本、不调用订单、不回滚 SQLite。

| Redis v2 结果 | 隔离 Worker 处理 |
|---|---|
| APPLIED / DUPLICATE / STALE_REJECTED | DELIVERED；旧版本被拒绝也可视为投递意图已安全处理 |
| VERSION_CONFLICT | 失败处理；不能覆盖已有同版本不同库存 |
| CACHE_UNAVAILABLE | FAILED + 下次重试时间；耗尽次数进入 DEAD |

重复投递是允许的；依靠版本协议和租约确认避免重复副作用，而非承诺 exactly-once 传输。崩溃留下的 PROCESSING 由到期恢复处理；这不等于已经验证真实多进程 kill。

## 4.3 Atomic version protocol

`RedisInventoryV2Service.update_inventory_v2()` 使用一次 Lua EVAL 原子完成读旧值、校验、比较版本与写入：

- 更高版本：APPLIED。
- 更低版本：STALE_REJECTED。
- 同版本同 stock：DUPLICATE。
- 同版本不同 stock：VERSION_CONFLICT。
- 非法记录或外部故障：CACHE_UNAVAILABLE；不能将坏记录当作零库存。

v2 不写 v1 Key。协议限定可安全表示的非负整数，并对读写快照执行 Schema 校验。

**Redis 清空或无持久化重启后，版本屏障会丢失；旧事件仍可能被接受。** Stage 4.3 已真实复现这一点。当前没有 epoch/fencing 冷启动全局屏障，不能把 rebuild 描述成解决了所有重启竞争。

# 5. Rebuild, Read Policy and Shadow

`InventorySnapshotRebuildService.rebuild()` 从 SQLite 读取 stock/version，按真实版本发布 Redis v2 快照，不伪造 Outbox 事件。缓存已有更高版本时，Lua 拒绝旧 rebuild。一次 rebuild 的完成不自动建立全局 cache-ready 事实。

`InventoryReadPolicyService.get_stock()` 每次先取得 SQLite 基线，调用方显式传入 cache_ready/rebuilding，默认 SQL_ONLY：

| 条件 | 状态 | 数据来源 |
|---|---|---|
| cache ready 且缓存版本 ≥ SQLite 基线版本 | READY | Redis v2；不标记 authoritative_confirmed |
| 同版本但 stock 冲突 | CACHE_UNAVAILABLE | SQLite，附冲突错误码 |
| 缓存缺失 / 未 ready | SQL_ONLY | SQLite；缺失有明确降级码 |
| 缓存版本较低 | STALE | SQLite |
| Redis 故障 | CACHE_UNAVAILABLE | SQLite |
| rebuilding | REBUILDING | SQLite |
| SQLite 无库存事实 | SQL_ONLY + unknown | stock=None，不当作有货 |

Redis 更高版本是当前显式策略允许的缓存参考，不证明它就是当前 SQLite 最新值；DB 错误不会被悄悄吞成确认有货。

`InventoryPolicyQueryService` 将逐商品结果汇总成 `BatchInventoryReadResult`，可显式注入 InventoryAgent。默认 InventoryAgent 仍创建旧 `InventoryQueryService`；`main.py` lifespan 仍调用旧 `InventorySyncService`，并未自动安装 v2 ReadPolicy 或 Worker。

Stage 4.7/4.8 的 Shadow 服务始终将旧路径作为 primary 返回，新路径仅比较 stock、available、status、source。默认 enabled=false、percentage=0；持久 CANARY 是配置状态，当前执行门禁将其降为 OFF，不发生真实流量晋升。

证据：[ReadPolicy](services/inventory_read_policy.py)、[Query Adapter](services/inventory_query_service.py)、[InventoryAgent](agents/inventory_agent.py)、[Control Plane](services/inventory_rollout_control_plane.py)。

# 6. Auditable Rollout Control Plane

控制面各动作必须由显式调用方触发，不是自动链式执行：

```text
Shadow → Observation / Metrics → Guard
                                  ↓ 人工 review
                               Approval
                                  ↓ 显式 execute
                         Executor → 新 ConfigVersion
                                  ↓ 显式 apply（模拟）
                         DeploymentApply → Runtime

Execution → Rollback Proposal → 人工 Approval → Rollback Simulator
                                               ↓
                                           新 ConfigVersion
```

- **Config Repository**：追加版本，expected_version 校验；旧版本保留，更新以 SQLite 事务串行化。
- **Metrics**：请求级 shadow_total/timeout 与商品比较级 match/mismatch/unknown 不混用分母。unknown 可与比较结果重叠。
- **Observation**：先保存 START；终态 SUCCESS/FAILED/TIMEOUT、latency_ms 与 metrics 原子保存。计时针对 shadow 生命周期，不是整次 API 延迟或生产服务 SLO。
- **Guard**：读取证据、计算 mismatch/unknown/timeout rate 与延迟，输出 SAFE_TO_INCREASE / HOLD / ROLLBACK_REQUIRED；证据不足或损坏不能伪装 SAFE。阈值是开发策略，未验证生产收益。
- **Approval**：PENDING_REVIEW / APPROVED / REJECTED / EXPIRED；审批绑定版本、有效期和 Guard 证据，不自己改变配置。
- **Executor**：校验 APPROVED、有效期和 head 版本，原子保存新配置及 execution；仅模拟 SHADOW 配置执行。当前审批不绑定目标 percentage，属于仍需评估的授权边界。
- **Rollback**：依据 execution/source version 创建新版本，不删除或回写历史；Stage 4.14 起必须有合法已批准 Proposal，执行时再次验证 head。回滚恢复目标内容，不必然等于关闭，也可能恢复较高 percentage。

这些模块使用独立 RolloutControlBase；构造服务不会自动创建表、迁移业务库、发布真实灰度或调用 LLM。

# 7. Deployment and Runtime Reconciliation

## 7.1 Desired state != actual state

`InventoryDeploymentAdapter` 用 DeploymentApply、Runtime、audit 三类记录模拟部署。ConfigVersion 是期望状态；Runtime.applied_version/runtime_revision 是隔离数据库中的应用状态，**不是某个真实 FastAPI worker 的配置回执**。

apply 按 environment + idempotency key 及请求指纹去重，要求当前 head/预期 runtime revision 正确，禁止 CANARY 和倒退。Runtime、成功 receipt、audit 原子提交；失败不改变 Runtime。历史幂等回放不是“此刻 Runtime 仍相同”的证明。

## 7.2 Reconciliation only detects

```text
同一 SQLite READ transaction
  ├─ Config head
  ├─ simulated Runtime
  └─ latest successful Apply + Runtime linked Apply
       ↓ 比较版本、内容、证据
  ReconciliationResult
       ↓ 独立写事务
  result + audit（原子、重复观察幂等）

没有通向 apply / rollback / percentage 修改的自动执行箭头。
```

`RuntimeReconciler.reconcile(environment)` 的结果：

| 状态 | 检测含义 |
|---|---|
| CONFIG_MISSING | 无期望配置 |
| MISSING_RUNTIME | 有配置但无 Runtime |
| STALE_VERSION | Runtime 版本落后 |
| DRIFT | Runtime 超前或关键结构不合法 |
| CONTENT_MISMATCH | 同版本内容不同或相关内容结构异常 |
| EVIDENCE_MISMATCH | Apply 缺失、损坏或不能证明当前 Runtime |
| ALIGNED | 本次读快照中的配置、Runtime 和 Apply 证据一致 |

证据不一致优先阻止 ALIGNED。检测不创建缺失 Runtime、不覆盖 snapshot、不改 Config、不执行 rollback、不修复库存。它有审计写入副作用，但没有被检测对象的修复副作用。

相同观察事实使用确定性 ID，变化可产生新记录；结果与 audit 同事务保存，SQL 异常传播。读事务结束后再写审计，记录的是历史观察快照，不保证写审计时源状态仍未变化。history/audit 默认100条、上限1000条；details 仅保存环境、版本、revision 和 mismatch 类型，不保存用户 Query、商品库存或 LLM 原文。

证据：[Reconciler](services/inventory_runtime_reconciler.py)、[Schema](models/inventory_runtime_reconciliation_schema.py)、[Stage 4.16 报告](STAGE416_RUNTIME_RECONCILIATION_REPORT.md)。

# 8. Engineering Stages and Responsibilities

| 阶段 | 作用 / 主要输出 | 不包含的能力 |
|---|---|---|
| Stage 1 | inventory.version、事务 Outbox Schema、安全隔离迁移 | 不自动递增版本，不消费事件；create_all 不是存量迁移 |
| Stage 2 | SQLite 订单/版本/receipt/Outbox 原子 Producer | 不等待 Redis，不自动启动消费者 |
| Stage 3 | Redis v2 原子版本比较协议 | 不替换 v1，不解决清空后的全局版本屏障 |
| Stage 4.1 | 隔离 Outbox Repository、状态转换、租约领取与恢复 | 不直接兼容 Stage 1 的 LEASED Schema |
| Stage 4.2 | 显式 run_once Worker、协议结果映射、失败重试 | 不扣库存、不生成版本、不接入生产生命周期 |
| Stage 4.3 | disposable Docker Redis 7.x 真实 Lua、乱序并发和重启实验 | 非 Redis cluster、非生产 Redis 验收 |
| Stage 4.4 | SQLite authoritative snapshot → Redis v2 rebuild | 非自动 ready、非 epoch 设计 |
| Stage 4.5 | 按 SQLite 基线及缓存状态选择读取来源 | 非强一致缓存、非默认生产切换 |
| Stage 4.6 | InventoryAgent 可注入批量 ReadPolicy Adapter | 不修改订单与默认 API 库存路径 |
| Stage 4.7 | primary 保留、shadow 比较与本地关闭/回滚开关 | 非真实灰度晋升、非跨进程瞬时取消 |
| Stage 4.8 | 持久配置版本、状态和 metrics 控制面 | CANARY 仅意图，不执行新路径 primary |
| Stage 4.9 | Guard 风险评估 SAFE/HOLD/ROLLBACK_REQUIRED | 不自动 rollback，不修改 percentage |
| Stage 4.10 | 自动 START/终态/latency 证据与 Guard 数据来源 | 不将缺失证据算作成功，不承诺真实崩溃回收 |
| Stage 4.11 | 人工 Rollout Approval、有效期与审计 | 不执行配置变更，不代表生产管理员身份 |
| Stage 4.12 | Approval 后模拟 Executor、配置与 execution 原子保存 | 不部署 Runtime，不启用 CANARY |
| Stage 4.13 | 新版本式 Rollback Simulator，历史不删除 | 不直接影响真实节点；现已受4.14审批限制 |
| Stage 4.14 | Rollback Proposal → 人工审批 → 执行审计 | 不允许无审批直接 rollback |
| Stage 4.15 | 幂等 DeploymentApply、模拟 Runtime 与不一致检测 | 不将 Config 自动视为已应用；没有远程 driver |
| Stage 4.16 | Config/Runtime/Apply Reconciliation 与有界审计 | **只检测，不自动修复** |

阶段号表示开发演进，不意味着这些模块已经自动串入 FastAPI。特别是 Repository/Worker 与业务 Outbox Schema 的差异、旧 v1 启动同步、模拟 Runtime 的范围，都需要后续独立审批与验证。

# 9. Reliability Design Principles

1. **Single source of truth**：SQLite 是库存和订单权威；Redis 是可重建缓存。Config 是 desired state，不能替代 Runtime 应用证据。
2. **Explicit state transition**：状态转换由业务条件、版本、租约和审批控制；UNKNOWN、FAILED、degraded 不合并为虚假成功。
3. **Idempotency first**：订单 receipt、product/version 唯一事件、Redis DUPLICATE、deployment receipt 和 reconciliation ID 各自约束对应边界；不把一次传输超时当成未执行证明。
4. **No hidden side effects**：Guard/Approval 不执行配置变更；Reconciliation 只检测并写审计。DDL、apply、rollback、事件消费需要明确入口；没有构造服务即启动后台写任务的隐式约定。
5. **Auditability**：版本、observation、审批、execution、apply、Runtime、reconciliation 建立可追溯关联。当前是 SQLite 事务审计，不是已验证的防篡改审计平台。
6. **Fail closed**：审批过期、head 冲突、证据缺失、CANARY 未启用时拒绝危险控制动作。读取可有明确降级，但 unknown 不能伪装实时有货；外部错误与程序异常不能一律吞成成功空结果。
7. **Separate desired state and actual state**：Executor 写 Config，Adapter 显式模拟 apply，Reconciler 独立观察。ALIGNED 只证明一次隔离快照一致，不证明真实多节点一致或生产部署健康。

这些原则是已实现边界的解释，不是所有故障均已消除的保证。Outbox 状态兼容、Redis 清空版本丢失及生产部署证据仍有明确缺口。

# 10. Current Engineering Boundary

当前已完成：源码级架构设计、隔离 SQLite/Fake 依赖测试、模拟 Rollout 控制面，以及报告中一次 disposable **单实例** Docker Redis 7.4.11 Lua 协议验证。已存在的认证实现也只按独立部署配置验证，不等于生产 IAM。

以下没有完成生产级验证：

- **真实 Redis 集群**：未验证 cluster slot、故障转移、复制滞后或集群持久化恢复。
- **Kubernetes 部署**：没有已经验证的 Operator、滚动部署或真实节点 apply 回执。
- **多节点 Runtime**：数据库中的模拟状态不能代表多个运行节点；临时 SQLite 多 engine 并发测试不等于多 OS 进程/多节点故障验收。
- **生产 IAM**：未验证真实身份生命周期、凭据轮换和控制面生产授权；actor/environment 标签不能授予权限。
- **真实订单流量**：未执行真实下单、业务库存扣减、生产迁移或线上收益实验。

最新 [Stage 4.16 报告](STAGE416_RUNTIME_RECONCILIATION_REPORT.md) 记录完整安全回归：**896 passed / 0 failed / 9 skipped / 2 xfailed / 1 warning，166.59s**。这是该报告的既有结果，本文编写未重新执行 pytest。8项 Docker 测试为 opt-in 跳过，另1项缺少 Lua runtime；warning 为 Windows Chroma 临时 mmap 清理提示。2个既有 strict xfail 仍在 `tests/test_order_inventory_consistency.py`，不算已修复；其中旧 ACK 丢失测试也不应被包装成新事务仍等待 Redis 的证据。

`/health` 当前只返回 healthy，不能据此证明数据库、Redis、LLM、Worker 和所有 Runtime 均 ready。没有默认生产 Outbox 消费者接入，没有跨两套 Outbox Schema 的已批准迁移，也没有 Redis 重启 epoch 屏障。

结论：这是具备较完整隔离工程证据的 Multi-Agent 应用与可靠性模拟控制面，**不是已通过真实生产环境验收的库存发布或部署系统**。Reconciliation 的职责止于发现和审计；任何实际修复、生产切换或迁移必须另行设计、审批与验证。
