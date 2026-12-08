# Multi-Agent Ecommerce System

## 1. 项目简介

面向中文商品推荐请求，把预算、品类、品牌、场景与排除项转成结构化意图，再将其转成可校验的执行计划。推荐流程关注候选商品如何产生、库存来自哪里、文案是否越过已确认的事实，以及失败时如何留下可解释的证据。

## 2. 系统架构

```mermaid
flowchart TD
    Demo["离线 CLI / Workflow Chat"] --> Query["UserQueryAgent"]
    Factory["独立运行时工厂"] --> Query
    Query --> Plan["PlannerAgent 与计划校验"]
    Plan --> Graph["QueryGraphExecutor"]
    Graph --> Product["商品过滤、召回与排序"]
    Product --> Inventory["库存 Agent 或演示端口"]
    Inventory --> Copy["营销 Agent 或演示端口"]
    Copy --> Guard["响应校验与执行证据"]
    Factory -. 注入 .-> Product
    Factory -. 注入 .-> Inventory
    Factory -. 注入 .-> Copy
    API["认证推荐 API"] --> Rec["Supervisor / 推荐 LangGraph"]
    Rec --> Roles["画像、推荐、库存、营销"]
    Roles --> Infra["SQL、Redis、MCP 与 LLM"]
    Rec --> Memory["记忆与实验上下文"]
```

`/workflow/chat` 由 `main.py` 组装基于本地合成目录的隔离链路。独立的 `WorkflowRuntimeFactory` 为显式注入的业务端口提供运行时。受认证的 `/api/v1/recommend`、`/api/v1/recommend/graph` 分别由 Supervisor 和推荐图承接。

## 3. 核心功能

| 模块 | 职责 |
| --- | --- |
| 用户查询与规划 | 归一化中文别名，解析约束和澄清需求，生成结构化步骤并校验依赖和输入。LLM 意图与规划有独立的契约、校验和接入代码。 |
| 商品推荐 | 本地目录路径先筛选品类、预算、品牌等约束，再按偏好计算规则分。独立混合检索模块支持关键词、BM25、向量候选以及 RRF 融合。 |
| 库存与营销 | 库存 Agent 批量查询库存并区分上游证据状态。营销 Agent 可连接配置的 LLM，工作流校验商品身份、价格及可用证据。 |
| 用户画像与记忆 | 持久化行为和反馈，构建受限上下文。SQLite 保存业务记忆，Redis 支持特征及库存读缓存。 |
| 工具与订单 | MCP 客户端管理 stdio 会话，服务端提供商品、库存和订单工具。订单服务包含事务、幂等处理与库存 Outbox。 |
| 评估 | 包含意图、规划、检索、工作流、工具选择及性能评估代码，可通过隔离端口采集结果。 |

## 4. 核心技术实现

- **规划与执行**　`query_parser.py`、`query_normalizer.py` 和 `user_query_agent.py` 产出 `ValidatedUserIntent`。`planner_agent.py` 生成 `ExecutionPlan`，`query_workflow_service.py` 接入校验和 `query_graph_executor.py`。
- **检索与排序**　`product_retrieval_service.py` 与 `product_ranking_service.py` 实现目录过滤及打分。`hybrid_product_retriever.py` 与 `retrieval_fusion.py` 提供可独立调用的多路召回。业务推荐 Agent 另有 SQL/MCP 查询及语义加权路径，具体由运行配置决定。
- **证据**　候选与检索来源由检索模型承接，工作流追踪记录节点、计划步骤和降级状态。响应 guard 校验输出与可见候选、库存及确认约束的一致性。
- **运行时装配**　`DEMO` 使用合成 Catalog 与演示库存和文案。`REALISTIC` 接收商品查询、批量库存查询和营销端口。`REALISTIC_FULL` 接收严格商品查询、库存 Agent、营销 Agent，通过三个业务适配器执行，依赖失败以结构化错误返回。它是 Python 接口，配置与注入示例见 `tests/test_real_runtime_e2e.py`。

## 5. 项目目录结构

| 路径 | 内容 |
| --- | --- |
| `main.py`、`routers/` | FastAPI、工作流、订单、记忆接口 |
| `agents/`、`prompts/` | 角色实现、意图与 Planner prompts |
| `orchestrator/`、`services/` | 推荐图、工作流、召回排序、校验与业务适配 |
| `memory/`、`models/`、`config/` | 记忆契约、SQLAlchemy Schema、运行配置 |
| `mcp_server/` | 商品、库存、订单工具 |
| `data/`、`knowledge/` | 60 条合成演示商品、查询别名配置及能力说明 |
| `scripts/`、`evaluation/`、`tests/`、`docs/` | 启动、评估、测试与原项目技术说明 |

## 6. 技术栈

Python 3.12、FastAPI、Pydantic、LangGraph、LangChain OpenAI、MCP、SQLAlchemy、SQLite、Redis。可选语义检索依赖 Chroma 和 Sentence Transformers。

## 7. 环境搭建

```shell
conda create -n ecommerce-agent python=3.12 -y
conda activate ecommerce-agent
python -m pip install -r requirements.txt
```

可选模型、Redis、凭据和开发测试依赖见 [ENVIRONMENT.md](ENVIRONMENT.md)。

## 8. 项目运行

无需密钥、Redis 或数据库即可运行独立 CLI。

```shell
python -m scripts.run_workflow_demo --query "推荐3000元以内的拍照手机" --top-k 2
```

从项目根目录启动 API。先按 [环境说明](ENVIRONMENT.md#离线运行和-http) 配置客户端，浏览器打开 `http://127.0.0.1:8000/docs`，尝试 `POST /workflow/chat` 请求 `{"query":"推荐3000元以内的拍照手机"}`。完整应用启动时会尝试初始化库存同步。独立 CLI 可直接运行。

```shell
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

## 9. 测试与验证

`tests/test_workflow_chat_http.py` 检查合成目录的 HTTP 流程，`tests/test_real_runtime_e2e.py` 检查隔离数据库和受控依赖下的全模式装配。见环境文档中的验证命令和本次实际结果。

## 10. 项目局限与注意事项

演示目录、库存和营销输出均为合成内容。真实推荐、实时库存与外部营销需要自行配置和验证对应接入。语义索引须用自己的商品资料重建。评估运行器随项目保留，历史评估集和报告需要自行生成或准备。

## 11. 后续优化方向

为真实供应链端口建立稳定的契约测试，增加不同检索策略的同集对比，并用经授权的测试环境验证库存降级与文案约束。

