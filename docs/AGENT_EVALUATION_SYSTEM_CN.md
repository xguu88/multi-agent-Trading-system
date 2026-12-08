# Multi-Agent Evaluation System 智能体性能评估系统

本文档描述独立于生产链路的 `evaluation/`。该系统只观察公开接口并通过依赖注入使用临时测试 SQLite、Fake Redis 和 Fake MCP；不会写入 `ecommerce.db`、真实 Redis，也不改变 Agent、Supervisor 或 LangGraph。

## 1. 为什么需要 Agent Evaluation

传统单元测试验证一个函数是否符合固定预期；智能体系统还需要验证任务完成、工具选择、参数、节点路由、多 Agent 协作、降级恢复、业务一致性和延迟分布。评估系统把这些信号统一成可重复的数据集、指标和报告。

## 2. Dataset / Evaluator / Metrics 三层结构

- Dataset：JSON 用例只描述输入和可审计期望。
- Evaluator：调用生产公开接口，注入隔离依赖，记录实际结果。
- Metrics：纯函数计算准确率、一致性、P50/P95/P99 等。

`runner.py` 负责套件编排、阈值判定和 baseline；`MarkdownReporter` 只负责呈现。

## 3. 与传统 pytest 测试的区别

pytest 保护代码契约并快速定位回归；Evaluation 面向系统能力，允许批量数据集、统计指标、阈值、失败样本和版本对比。`tests/evaluation/` 反过来验证评估框架本身正确且无副作用。

## 4. BFCL 思想如何用于 MCP

工具套件借鉴 BFCL 的结构化判定：分别比较工具名和参数，而不是仅看最终自然语言。指标包含 Tool Selection Accuracy、Argument Accuracy、Execution Success 和 Unnecessary Tool Rate。这里是项目内基准，不声称复现完整 BFCL 榜单。

## 5. 为什么 GAIA 不直接作为主 Benchmark

GAIA 面向开放世界、多步骤、跨来源问答；本项目核心是有明确业务约束的推荐、库存和订单。直接用 GAIA 无法覆盖 Redis/SQLite 一致性或订单事务，因此仅借鉴其任务完成思想，主基准使用项目数据集。

## 6. 为什么确定性业务任务不用 LLM Judge

价格、类目、库存、工具参数、路由和事务均可精确比较。用 LLM Judge 会引入随机性、成本和不可审计偏差。Judge 仅保留给画像与营销文案；默认关闭且报告 `SKIPPED`。

## 7. LangGraph 如何评估

图套件读取编译后节点与边，调用生产 `route_purchase`，验证推荐路径不触发订单、确认购买才进入订单，并核对 `scene` 等状态字段。它不重建或修改图。

## 8. Redis / SQLite 一致性如何评估

库存套件在内存字典中构造数据库真值和缓存镜像，按 product_id 比较，得到 RedisSQLiteConsistencyRate。批量、缺失 Key、零库存、低库存、MCP 回退和 product.stock 回退均有独立 case；真实 Redis 不会被访问。

## 9. 订单事务如何评估

每个订单 case 创建独立临时 SQLite 数据库并注入 Fake InventorySyncService，覆盖成功、数量 2、商品不存在、库存不足、非法参数、并发竞争及 Redis 写失败回滚。临时文件位于报告目录，关闭引擎后立即删除；生产数据库不参与。

## 10. 性能 P50 / P95 / P99 含义

P50 是中位延迟，代表典型请求；P95 和 P99 观察长尾。性能套件同时给出 mean/min/max/std，默认对推荐、Graph、订单三条 API 路径各执行 20 次。它使用隔离的进程内依赖和临时订单库；token 无可靠数据时明确写 `UNAVAILABLE`。

## 11. Failure Recovery 评估

故障套件通过 Fake MCP、Fake Redis、空 Repository 和非法输入模拟不可用场景，衡量 FailureRecoveryRate、FallbackSuccessRate 与 ErrorRate。不会停止 Docker、Redis 或篡改生产配置。

## 12. Baseline Regression 机制

首次 `--suite all` 会在 `evaluation_reports/baseline.json` 建立基线，也可显式 `--save-baseline` 覆盖。`--compare-baseline` 对数值指标输出 baseline、current、delta 和 IMPROVEMENT/REGRESSION/UNCHANGED。性能指标越低越好需要结合指标名称解读；业务准确率越高越好。

## 13. 如何运行评估

在项目 Python 目录执行：

```powershell
python scripts/run_evaluation.py --suite recommendation
python scripts/run_evaluation.py --suite inventory
python scripts/run_evaluation.py --suite order
python scripts/run_evaluation.py --suite tools
python scripts/run_evaluation.py --suite graph
python scripts/run_evaluation.py --suite robustness
python scripts/run_evaluation.py --suite performance --runs 20
python scripts/run_evaluation.py --suite all --compare-baseline
```

## Isolated Performance 与 Real E2E Performance 区别

`--suite performance`（也可写 `performance-isolated`）保留原有隔离性能评估。它直接运行Python、Graph和业务逻辑，注入Fake/隔离依赖，用于稳定的代码回归与算法开销对比，不包含真实HTTP、网络、stdio MCP或外部LLM延迟。

`--suite performance-e2e` 只通过 `http://127.0.0.1:8000` 调用真实FastAPI，覆盖Supervisor、LangGraph、Agent、MCP、Redis、SQLite、LLM以及进程通信，面向真实用户体验。运行前必须自行启动服务；评估器不会自动启动Uvicorn。两套数字口径不同，不能直接拿隔离的毫秒数与真实E2E延迟比较。

Real E2E默认先执行3次warmup，再对推荐和Graph各顺序采样20次：

```powershell
python scripts/run_evaluation.py --suite performance-e2e --runs 20 --warmup 3
```

PowerShell多行形式：

```powershell
python scripts/run_evaluation.py `
  --suite performance-e2e `
  --runs 20 `
  --warmup 3
```

真实订单默认不执行。虽然CLI接受 `--include-order-write`，但当前系统没有安全的公开HTTP库存恢复和测试订单清理接口，评估器会继续将Order E2E标记为 `SKIPPED`，不会直接访问数据库绕过E2E边界。报告中的RPS是顺序采样RPS，不是并发压测吞吐量。

E2E baseline使用 `e2e.*` key，隔离性能使用 `isolated.*` key，二者不会混合。首次真实运行可执行：

```powershell
python scripts/run_evaluation.py --suite performance-e2e --runs 20 --warmup 3 --save-baseline
```

## LLM Judge

Judge默认关闭，只允许评价 `UserProfileAgent` 和 `MarketingCopyAgent`。价格、库存、订单、工具参数、Redis/SQLite一致性和LangGraph路由继续使用确定性规则，禁止交给LLM判断。

Judge使用独立配置，避免无意复用生产密钥：

```dotenv
EVAL_LLM_JUDGE_ENABLED=false
EVAL_LLM_JUDGE_MODEL=
EVAL_LLM_JUDGE_API_KEY=
EVAL_LLM_JUDGE_BASE_URL=
```

显式启用后，MarketingCopy按Relevance、Factuality、Fluency、Personalization、Safety评分；UserProfile按Consistency、EvidenceSupport、PreferenceAccuracy评分，均为1–5分严格JSON。温度固定为0，解析失败最多重试1次。独立配置缺失时自动 `SKIPPED`，不会让 `suite all` 失败。如果Judge与生产模型相同，报告会标记 `Judge Model Same As Production Model: YES`，提醒存在同模型自评偏差。

报告写入 `evaluation_reports/ecommerce_agent_eval_YYYYMMDD_HHMMSS.md`。总评严格由 `evaluation/config.py` 的项目专用阈值得出：关键一致性或路由低于阈值为 FAIL，非关键 case 失败为 WARNING，全部确定性 case 通过为 PASS。
