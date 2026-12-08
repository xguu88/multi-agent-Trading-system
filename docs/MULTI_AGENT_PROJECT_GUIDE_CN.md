# Multi-Agent E-Commerce System 项目技术指南

本文档描述当前 Python 项目的真实代码与运行链路。文中将“已经实现”和“规划能力”明确分开，避免把注释或占位代码误认为生产能力。

## 1 项目介绍

这是一个面向电商推荐场景的多 Agent 后端示例。系统接收用户、场景和行为上下文，通过用户画像、商品推荐、库存决策、营销文案四类 Agent 协作，最终返回推荐商品和文案。

项目主要解决以下问题：

- 将用户画像、推荐、库存、文案等不同职责拆分，降低单一流程的复杂度。
- 使用 Supervisor 或 LangGraph 表达多步骤、可并行的调用关系。
- 通过统一 Schema 保证 API、Agent 和编排层之间的数据结构稳定。
- 使用 Redis 提供实时库存读写，同时在 Redis 故障时保留本地库存降级能力。

当前主要技术包括：

- FastAPI：HTTP API、生命周期和响应校验。
- LangChain：通过 `ChatOpenAI` 兼容接口调用 DeepSeek。
- LangGraph：用 State、Node、Edge 组织另一条推荐流程。
- DeepSeek：用户画像、推荐重排和营销文案的 LLM 能力来源。
- Multi-Agent：四类业务 Agent 与统一 `BaseAgent` 执行框架。
- Redis：库存初始化、同步和实时库存查询。

## 2 项目整体架构

```mermaid
flowchart TD
    U[User] --> API[FastAPI]
    API -->|/api/v1/recommend| SUP[SupervisorOrchestrator]
    API -->|/api/v1/recommend/graph| LG[LangGraph]

    SUP --> UPA[UserProfileAgent]
    SUP --> PRA[ProductRecAgent]
    SUP --> IA[InventoryAgent]
    SUP --> MCA[MarketingCopyAgent]

    LG --> UPA
    LG --> PRA
    LG --> IA
    LG --> MCA

    UPA --> LLM[DeepSeek LLM]
    PRA --> LLM
    MCA --> LLM
    IA --> RIS[RedisInventoryService]
    RIS --> REDIS[(Redis)]

    API -. startup .-> ISS[InventorySyncService]
    ISS --> REDIS
    DB[(SQLite)] --> DS[DatabaseService]
    DS --> REPO[ProductRepository]
    REPO --> PRA
    DS --> ISS
    MOCK[MOCK_PRODUCTS<br/>初始化与故障 fallback] -.-> DB
    MOCK -.-> REPO

    SVC[Services: A/B Test / Metrics / Feature Store] --> SUP
```

两条 API 编排入口共享 Agent 和数据模型，但执行载体不同：生产示例入口直接调用 Supervisor，展示入口调用已编译的 LangGraph。

## 3 当前真实运行架构

### 3.1 已经实现

- FastAPI 应用、健康检查、推荐、图流程、实验和指标接口。
- DeepSeek 兼容接口配置与三处 LLM 调用：用户画像、推荐重排、营销文案。
- `BaseAgent` 统一执行、重试、耗时记录和失败结果降级。
- Supervisor 的三阶段编排：画像/召回并行，重排/库存并行，最后生成文案。
- LangGraph 的显式状态图和节点顺序。
- A/B 分桶、Thompson Sampling 状态和内存指标记录。
- SQLite `products` 与 `inventory` 表构成运行时商品及库存数据源。
- `MOCK_PRODUCTS` 保留为数据库初始化来源与数据库故障时的推荐 fallback。
- `DatabaseService` 提供异步商品和库存查询，`ProductRepository` 将 ORM 数据转换为现有 Pydantic Product。
- Redis 库存读取：`RedisInventoryService`。
- Redis 库存写入与启动初始化：`InventorySyncService`。
- Redis 查询失败时回退到 `Product.stock`。
- Redis 写入失败时记录 warning 并继续启动。

### 3.2 尚未实现或仍为占位

- Milvus 真实向量召回。`ProductRecAgent.vector_store` 当前为 `None`，召回优先来自 SQLite。
- MCP 工具调用。当前代码没有实际 MCP client 或工具执行链。
- MySQL/WMS 库存系统。库存权威源当前是 Redis 与 `Product.stock`，没有真实 WMS 同步。
- `UserProfileAgent.feature_store` 的运行时注入。`FeatureStore` 已有代码，但当前 Agent 默认使用请求上下文 fallback。
- SQLAlchemy 业务数据持久化。配置中有 `database_url`，当前推荐链路未使用。
- Prometheus 暴露与持久化监控。当前 `MetricsCollector` 是进程内存实现。

## 4 项目目录说明

### 4.1 根目录

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `main.py` | 创建 FastAPI、全局组件、生命周期和路由 | HTTP 请求、环境配置 | HTTP 响应 | 调用 Supervisor、LangGraph、启动库存同步、指标服务 |
| `requirements.txt` | 声明 Python 依赖 | 安装工具读取 | 依赖环境 | 被部署和开发环境使用 |
| `.env` / `.env.example` | 保存或示例化 `ECOM_` 配置 | 环境变量值 | `Settings` 实例字段 | 被 Pydantic Settings 读取 |

### 4.2 config

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `config/settings.py` | 定义应用、LLM、Redis、Milvus、数据库、Agent 超时配置 | `.env` 与系统环境变量 | 缓存的 `Settings` | main、Agent 和 Redis 服务构造逻辑读取 |
| `config/__init__.py` | 导出 `Settings`、`get_settings` | 无 | 包级导出 | 供项目其他模块统一导入 |

配置使用 `env_prefix="ECOM_"`。例如字段 `redis_host` 对应环境变量 `ECOM_REDIS_HOST`。

### 4.3 models

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `models/schemas.py` | 定义用户、商品、请求、响应和各 Agent 结果 | Python 字典或对象 | Pydantic 模型 | FastAPI、Agent、Supervisor、Graph 共用 |
| `models/database_models.py` | 定义 SQLAlchemy 商品和库存 ORM | 数据库行 | `ProductModel`、`InventoryModel` | DatabaseService 与初始化脚本使用 |
| `models/__init__.py` | 聚合导出 Schema | 无 | 包级模型接口 | 便于外部模块导入 |

当前 `RecommendationResponse.agent_results` 的类型是 `dict[str, AgentResult]`。因此 FastAPI 对最终响应序列化时保留各 Agent 的通用字段和 `data`，但子类专有字段（例如 `InventoryResult.low_stock_alerts`）不一定出现在 HTTP JSON 中；这些字段在 Supervisor 内部接收的具体结果对象上仍然存在。本轮按兼容性限制没有修改该 Schema。

### 4.4 agents

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `agents/base_agent.py` | 统一 `run()`、重试、计时、错误降级 | Agent 关键字参数 | `AgentResult` 或子类 | 所有具体 Agent 继承 |
| `agents/user_profile_agent.py` | 收集行为并调用 LLM 形成画像 | `user_id`、`context` | `UserProfileResult` | Supervisor/Graph 调用，内部调用 DeepSeek |
| `agents/product_rec_agent.py` | 商品召回和 LLM 重排 | `UserProfile`、数量 | `ProductRecResult` | Supervisor/Graph 调用，使用 ProductRepository 和 DeepSeek |
| `agents/inventory_agent.py` | 查询库存、过滤无货、生成预警和限购 | `list[Product]` | `InventoryResult` | Supervisor/Graph 调用，内部调用 RedisInventoryService |
| `agents/marketing_copy_agent.py` | 选择模板、生成文案、过滤禁用词 | 用户画像、最终商品 | `MarketingCopyResult` | Supervisor/Graph 调用，内部调用 DeepSeek |
| `agents/__init__.py` | 汇总导出 Agent | 无 | 包级 Agent 接口 | 编排层使用 |

### 4.5 orchestrator

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `orchestrator/supervisor.py` | 直接编排四类 Agent 并聚合响应 | `RecommendationRequest` | `RecommendationResponse` | `/api/v1/recommend` 调用 |
| `orchestrator/graph.py` | 定义并编译 LangGraph 状态图 | `PipelineState` | 最终图状态 | `/api/v1/recommend/graph` 调用 |
| `orchestrator/__init__.py` | 导出两种编排入口 | 无 | 包级接口 | main 使用 |

### 4.6 services

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `services/redis_inventory.py` | 从 Redis 查询单个商品库存 | `product_id` | `int` 或 `None` | InventoryAgent 调用 |
| `services/inventory_sync.py` | 从数据库读取库存并写入 Redis，同时兼容显式商品列表 | 数据库库存或商品列表 | 成功布尔值或成功数量 | FastAPI lifespan 调用 |
| `services/database.py` | 管理异步 SQLAlchemy Engine、Session、查询与种子写入 | 数据库 URL、商品 ID | ORM 商品/库存或数量 | Repository、InventorySyncService、初始化脚本调用 |
| `services/product_repository.py` | 数据库优先的商品仓储与 Pydantic 转换 | DatabaseService、fallback 商品 | `list[Product]` | ProductRecAgent 调用 |
| `services/feature_store.py` | Redis 用户行为、实时特征与离线标签代码 | 用户行为与用户 ID | 特征字典 | 当前未注入 UserProfileAgent |
| `services/ab_test.py` | 一致性分桶、实验配置和 Thompson Sampling | 用户 ID、实验 ID、结果 | 实验组或统计 | main、Supervisor、Graph 调用 |
| `services/metrics.py` | 记录 Agent 和业务内存指标 | 调用结果、事件 | 聚合统计字典 | main 的推荐接口和 metrics 接口调用 |
| `services/__init__.py` | 导出部分通用服务 | 无 | 包级服务接口 | 可供外部模块使用 |

### 4.7 tests

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `tests/test_ab_test.py` | 验证分桶、分布、Thompson Sampling 和指标 | 构造的实验数据 | pytest 断言结果 | 测试 ABTestEngine |
| `tests/test_redis_inventory.py` | 验证 Redis 命中、缺失和故障 fallback | FakeRedis、Product | pytest 断言结果 | 测试 RedisInventoryService 与 InventoryAgent |
| `tests/test_inventory_sync.py` | 验证单条写入、批量写入和 Redis 故障 | FakeRedis、Product | pytest 断言结果 | 测试 InventorySyncService |
| `tests/test_database_service.py` | 验证建表、商品/库存查询及数据库到 Redis/Agent 闭环 | 内存 SQLite、FakeRedis | pytest 断言结果 | 测试 DatabaseService 与 InventorySyncService |
| `tests/test_product_repository.py` | 验证数据库优先与 MOCK fallback | 内存 SQLite、故障服务 | pytest 断言结果 | 测试 ProductRepository |

### 4.8 scripts

| 文件 | 作用 | 输入 | 输出 | 调用关系 |
|---|---|---|---|---|
| `scripts/init_database.py` | 默认仅建立缺失业务表；显式 `seed-demo` 只填充授权空库 | 显式目标或配置 URL；仅 seed 使用 MOCK_PRODUCTS | 表结构 / 新增数量 | 不替代记忆初始化或订单幂等迁移；见 DATABASE_INITIALIZATION_SAFETY.md |

## 5 请求完整流程分析

以 `POST /api/v1/recommend` 为例：

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI
    participant S as Supervisor
    participant UP as UserProfileAgent
    participant PR as ProductRecAgent
    participant INV as InventoryAgent
    participant CP as MarketingCopyAgent
    participant LLM as DeepSeek
    participant R as Redis

    User->>API: RecommendationRequest
    API->>S: recommend(request)
    par Phase 1
        S->>UP: user_id + context
        UP->>LLM: 用户行为分析
        LLM-->>UP: 画像 JSON
    and Phase 1
        S->>PR: user_profile=None, num_items*2
        PR->>DB: ProductRepository 查询 SQLite
        DB-->>PR: 数据库商品（失败则 MOCK fallback）
        PR-->>S: 商品粗召回
    end
    par Phase 2
        S->>PR: 用户画像 + num_items
        PR->>LLM: 推荐重排
        LLM-->>PR: 商品 ID 顺序
    and Phase 2
        S->>INV: raw_products
        loop 每个商品
            INV->>R: GET inventory:{product_id}
            alt Redis 有值
                R-->>INV: 实时库存
            else Key 缺失或 Redis 故障
                INV->>INV: 使用 product.stock
            end
        end
    end
    S->>S: 用 available_products 过滤重排结果
    S->>CP: 用户画像 + 最终商品
    CP->>LLM: 生成营销文案
    LLM-->>CP: 文案 JSON
    S-->>API: RecommendationResponse
    API-->>User: HTTP JSON
```

`BaseAgent.run()` 包裹每次执行，记录耗时并使用 Tenacity 最多尝试两次；最终异常会变成 `success=false` 的合法 `AgentResult`，避免异常直接穿透到 API。

## 6 Agent 详细说明

### 6.1 UserProfileAgent

- 输入：`user_id` 和请求 `context` 中的浏览、购买、活跃时段等行为。
- 流程：若未来注入 `feature_store` 则读取实时特征；当前默认用请求上下文或内置默认行为；调用 DeepSeek；解析 JSON 并校验用户分群。
- 输出：`UserProfileResult`，核心字段为 `profile`、原始分析和置信度。
- 降级：LLM 最终失败时由 BaseAgent 返回通用失败结果；LLM 返回非 JSON 时使用默认画像字段。

### 6.2 ProductRecAgent

- 输入：可选 `UserProfile` 和商品数量。
- 商品池：运行时优先由 `ProductRepository` 从 SQLite 读取；数据库异常或无数据时回退 `MOCK_PRODUCTS`。
- 流程：Repository 返回商品池；有画像时按偏好类目做启发式排序；调用 DeepSeek 输出商品 ID 顺序；补齐未被 LLM 返回的候选商品。
- 输出：`ProductRecResult`，包含商品列表、召回策略描述和候选统计。
- 未实现：`vector_store` 仍为空，当前没有 Milvus 查询。

### 6.3 InventoryAgent

- 输入：待校验的 `list[Product]`。
- 查询流程：优先调用 `RedisInventoryService.get_stock(product_id)`。
- fallback：Redis 返回 `None` 时使用当前 `Product.stock`；Redis 服务内部将缺失、超时、连接错误或非法值转换为 `None`。
- 决策：库存小于等于 0 时过滤；库存不高于 50 时产生 critical 告警；不高于 100 时产生 warning 告警；结合“新品/旗舰”标签计算限购。
- 输出：`InventoryResult`，包含可售商品 ID、库存告警、限购和计数。

### 6.4 MarketingCopyAgent

- 输入：用户画像和最终商品列表。
- 流程：按用户分群选择 Prompt；调用 DeepSeek；解析文案 JSON；将广告法禁用词替换为 `***`。
- 输出：`MarketingCopyResult`，包含文案、模板和原始模型响应。
- 空输入：商品列表为空时直接返回成功和空文案。

## 7 Supervisor 设计

Supervisor 用于集中处理依赖顺序、并行执行、结果聚合和失败后的字段 fallback。API 层只需要提交请求并接收最终模型，不需要理解每个 Agent 的细节。

```mermaid
flowchart TD
    S[Supervisor]
    S -->|Phase 1 并行| A1[UserProfileAgent]
    S -->|Phase 1 并行| A2a[ProductRecAgent: Recall]
    A1 --> P2[Phase 2]
    A2a --> P2
    P2 -->|并行| A2b[ProductRecAgent: Rerank]
    P2 -->|并行| A3[InventoryAgent]
    A2b --> F[库存过滤与截断]
    A3 --> F
    F --> A4[MarketingCopyAgent]
    A4 --> R[RecommendationResponse]
```

选择 Supervisor 的价值：

- 保证先有画像和粗召回，再执行重排与库存。
- 让互不依赖的任务通过 `asyncio.gather` 并行。
- 集中决定库存过滤、空结果 fallback 和最终数量。
- 集中附加请求 ID、A/B 实验组和总耗时。

## 8 LangGraph 设计

- State：`PipelineState` 是贯穿全图的 `TypedDict`，保存请求、画像、商品、库存 ID、文案、Agent 结果和耗时。
- Node：异步函数读取并更新 State，例如 `init_node`、`parallel_phase1`、`filter_node`。
- Edge：规定节点的确定性先后关系。
- Graph：`StateGraph(PipelineState)` 注册节点和边，最后 `compile()` 得到可异步调用的图。

当前项目图流程：

```mermaid
flowchart LR
    START([Start]) --> I[init]
    I --> P1[parallel_phase1<br/>profile + recall]
    P1 --> P2[parallel_phase2<br/>rerank + inventory]
    P2 --> F[filter]
    F --> M[marketing_copy]
    M --> A[aggregate]
    A --> END([End])
```

图中的并行不是通过分叉 Edge 实现，而是在 `parallel_phase1` 和 `parallel_phase2` 节点内部调用 `asyncio.gather`。两个分支接收 State 的浅拷贝，完成后再合并回主 State。

## 9 Redis 库存设计

### 9.1 数据结构

Redis 使用 String：

```text
Key:   inventory:{product_id}
Value: 十进制整数库存

示例：inventory:P001 = 100
```

当前代码不主动设置 TTL；库存持续时间由后续库存同步策略或运维策略决定。

### 9.2 写入流程

```text
SQLite inventory 表
  -> DatabaseService.get_all_inventory()
  -> InventorySyncService.sync_all_products()
  -> sync_product_stock(product_id, stock)
  -> Redis SET inventory:{product_id} stock
  -> 返回成功写入数量
```

FastAPI lifespan 在应用启动阶段执行批量同步。15 条全部成功时记录 `inventory_sync.startup_complete`；部分或全部失败时记录 warning，但继续完成应用启动。同步结束后关闭本次写入 client。

### 9.3 查询流程

```text
InventoryAgent._check_stock()
  -> RedisInventoryService.get_stock()
  -> Redis GET inventory:{product_id}
  -> bytes/string 转 int
```

### 9.4 fallback 流程

```text
Redis Key 不存在 / 连接失败 / 超时 / 数据非法
  -> RedisInventoryService 返回 None
  -> InventoryAgent 返回 product.stock
  -> 推荐请求继续执行
```

读写服务都使用 0.5 秒连接/命令超时、关闭 Redis 库默认重试，并在失败后短时熔断，避免一次请求或启动过程对多个商品重复等待。

## 数据库层接入

### 架构变化

旧流程：

```text
MOCK_PRODUCTS -> InventorySyncService -> Redis
MOCK_PRODUCTS -> ProductRecAgent
```

新流程：

```text
MOCK_PRODUCTS --仅初始化--> SQLite
SQLite -> DatabaseService -> InventorySyncService -> Redis -> InventoryAgent
SQLite -> DatabaseService -> ProductRepository -> ProductRecAgent
数据库失败 -> ProductRepository -> MOCK_PRODUCTS fallback
```

### 数据库 ER 图

```mermaid
erDiagram
    PRODUCTS ||--o| INVENTORY : "product_id"
    PRODUCTS {
        int id PK
        string product_id UK
        string name
        string category
        float price
        text description
        string brand
        string seller_id
        json tags
        string image_url
    }
    INVENTORY {
        int id PK
        string product_id FK,UK
        int stock
        datetime updated_time
    }
```

`ProductModel.product_id` 是业务唯一键；`InventoryModel.product_id` 通过外键与其建立一对零或一关系。商品与库存分表，使商品属性更新和高频库存更新可以分别演进。

### 初始化与运行时边界

- `scripts/init_database.py` 默认仅建立缺失的商品、库存、订单表，不填数据、不修改已有行；`create_all` 不升级已有表结构。订单幂等表仍使用独立迁移脚本。
- 演示商品只可用显式 `seed-demo --database-url <授权隔离SQLite目标> --confirm-isolated-demo` 填入全空数据库；非空表会被拒绝，没有覆盖/重置开关。具体前提及安全指令见 [数据库初始化安全说明](DATABASE_INITIALIZATION_SAFETY.md)。
- 初始化后，推荐运行时不直接依赖 MOCK；Repository 优先查询 SQLite。
- FastAPI 启动时不再传入 MOCK，而是由 InventorySyncService 通过 DatabaseService 读取 `inventory` 表。
- SQLite 不可用时，推荐商品回退 MOCK；库存同步记录 warning，FastAPI 继续启动；InventoryAgent 的 Redis→`product.stock` fallback 保持不变。

## 10 数据流图

```mermaid
flowchart TD
    MP[MOCK_PRODUCTS<br/>仅初始化与 fallback]
    INIT[init_database.py schema<br/>只建缺失表]
    SEED[显式 seed-demo<br/>授权 + 实际空库检查]
    DB[(SQLite<br/>products + inventory)]
    DS[DatabaseService]
    REPO[ProductRepository]
    START[FastAPI Startup]
    SYNC[InventorySyncService]
    REDIS[(Redis<br/>inventory:{product_id})]
    REC[ProductRecAgent]
    INV[InventoryAgent]
    FALLBACK[Fallback: product.stock]
    RESULT[库存过滤后的推荐结果]

    MP --> SEED
    SEED --> DB
    INIT --> DB
    START --> SYNC
    DB --> DS
    DS --> SYNC
    SYNC -->|SET inventory:*| REDIS
    DS --> REPO
    REPO --> REC
    MP -. Database 失败 .-> REPO
    REC --> INV
    INV -->|GET| REDIS
    REDIS -->|有值| INV
    REDIS -. 缺失或故障 .-> FALLBACK
    REC --> FALLBACK
    FALLBACK --> INV
    INV --> RESULT
```

## 11 工程设计分析

### 为什么 Redis 放在 Service 层

Service 封装连接、Key 规则、类型转换、超时、日志和故障处理。Agent 只表达“优先实时库存，否则 fallback”的业务决策，因此 Redis 更换、测试替身或未来迁移不会扩散到编排代码。

### 为什么 Agent 不直接操作数据库

Agent 的职责是业务决策，不是基础设施管理。直接操作 Redis/WMS 会让 Agent 同时承担连接、协议、重试和业务规则，增加测试难度，也会让未来接入 MCP/WMS 时改动 Agent 主流程。

### 为什么需要 fallback

库存是外部依赖。Redis 短暂故障不应使整个推荐 API 无响应。`Product.stock` 虽可能不是最新数据，但能维持服务可用；系统通过 warning 和 Agent 指标提示降级，而不是静默崩溃。

### 为什么需要配置管理

主机、端口、数据库编号、模型地址、密钥和超时在不同环境中不同。Pydantic Settings 提供默认值、类型转换、`.env` 加载和统一前缀，避免业务代码硬编码部署信息。

### 读写职责为什么分开

`RedisInventoryService` 是在线查询路径，强调低延迟和 fallback；`InventorySyncService` 是初始化/同步路径，强调写入数量和启动不阻断。分开后两个服务可独立测试、演进和监控。

## 12 当前项目改造记录

### 原始阶段

```text
InventoryAgent -> product.stock
```

库存只使用随商品对象携带的静态字段。

### Redis 查询改造

```text
InventoryAgent
  -> RedisInventoryService
  -> Redis GET inventory:{product_id}
  -> 失败时 product.stock
```

### Redis 写入闭环改造

```text
MOCK_PRODUCTS
  -> InventorySyncService
  -> Redis SET inventory:{product_id}
  -> InventoryAgent 实时 GET
```

### SQLite 数据源改造

```text
MOCK_PRODUCTS（仅初始化）
  -> SQLite products / inventory
  -> DatabaseService
  -> ProductRepository -> ProductRecAgent
  -> InventorySyncService -> Redis -> InventoryAgent
```

### MCP Agent 工具调用改造

```text
InventoryAgent
  -> InventoryQueryService
  -> MCPClient -> MCP Server -> RedisInventoryService / DatabaseService
  -> MCP 失败时 RedisInventoryService
  -> 仍失败时 product.stock

ProductRecAgent
  -> ProductQueryService
  -> MCPClient -> MCP Server -> ProductRepository -> DatabaseService
  -> MCP 失败时本地 ProductRepository
  -> Database 失败时 MOCK_PRODUCTS
```

Agent 仅依赖 Query Service，不负责启动 MCP Server，也不知道最终数据来自 MCP、Redis、SQLite 还是 MOCK。MCP 可通过 `ECOM_MCP_ENABLED` 整体关闭；关闭后直接走改造前的本地 Service/Repository 路径。

## Agent MCP Tool Calling架构

### 职责边界

旧的数据调用方式：

```text
Agent -> Service -> Database / Redis
```

接入后的数据调用方式：

```text
Agent
  -> Query Service
  -> MCP Client
  -> stdio MCP Server
  -> Business Service / Repository
  -> Database / Redis
```

`MCPClient` 统一负责 Server 进程启动、stdio 通信、Session、超时、异常捕获和日志；Agent 不直接管理 MCP 生命周期。MCP Tool 只调用已有 Service/Repository，不直接执行 SQL，也不直接创建 Redis 协议调用。

### MCP 工具与 Agent 映射

| Agent / 用途 | Query Service | MCP Tool | MCP Server 后端 |
|---|---|---|---|
| InventoryAgent 查询实时库存 | InventoryQueryService | `get_inventory_stock` | RedisInventoryService，缺失时 DatabaseService |
| ProductRecAgent 商品召回 | ProductQueryService | `search_products` | ProductRepository → DatabaseService |
| OrderAgent 创建订单 | MCPClient | `place_order` | OrderService → DatabaseService + InventorySyncService |
| 独立健康检查 | MCPClient | `health_check` | MCP Server 状态 |

### Fallback 策略

```mermaid
flowchart LR
    IA[InventoryAgent] --> IQ[InventoryQueryService]
    IQ -->|MCP enabled| MC1[MCP get_inventory_stock]
    MC1 -->|成功| STOCK[库存值]
    MC1 -. 超时/异常/无库存 .-> RI[本地 RedisInventoryService]
    IQ -->|MCP disabled| RI
    RI -->|命中| STOCK
    RI -. 缺失/异常 .-> PS[product.stock]

    PA[ProductRecAgent] --> PQ[ProductQueryService]
    PQ -->|MCP enabled| MC2[MCP search_products]
    MC2 -->|成功，含有效空列表| PRODUCTS[候选商品]
    MC2 -. 超时/异常/无效响应 .-> PR[本地 ProductRepository]
    PQ -->|MCP disabled| PR
    PR --> DB[(SQLite)]
    DB -. 不可用 .-> MOCK[MOCK_PRODUCTS]
    PR --> PRODUCTS
    MOCK --> PRODUCTS
```

InventoryAgent 的最终 `product.stock` fallback、库存过滤、低库存判断和限购规则保持不变。ProductRecAgent 的 MCP/Repository 只替换召回数据来源，后续偏好排序、截断和 LLM rerank 保持不变。

### LangGraph 与 MCP 的关系

```mermaid
flowchart TD
    API[FastAPI API] --> ORCH[Supervisor / LangGraph]
    ORCH --> UP[UserProfileAgent]
    ORCH --> PR[ProductRecAgent]
    ORCH --> INV[InventoryAgent]
    ORCH --> COPY[MarketingCopyAgent]
    PR --> PQ[ProductQueryService]
    INV --> IQ[InventoryQueryService]
    PQ --> MCP[MCP Client + MCP Server]
    IQ --> MCP
    MCP --> SERVICES[已有 Business Services]
    SERVICES --> DATA[(SQLite / Redis)]
```

LangGraph 和 Supervisor 继续负责 Agent 节点的流程编排、状态传递与执行顺序；MCP 只负责节点内部的标准化工具调用。订单阶段只为 LangGraph 增加显式确认后的条件分支，没有修改 Supervisor、已有 API 路由或 Response Schema。

## 订单Agent业务闭环

### 从查询工具到写业务状态

旧能力只读取业务数据：

```text
Agent
  -> MCP Tool
  -> Business Service
  -> 查询 Database / Redis
```

订单闭环增加受控的状态写入：

```text
OrderAgent
  -> MCP place_order
  -> OrderService
  -> 同一数据库事务：创建订单 + 扣减 SQLite 库存
  -> InventorySyncService 更新 Redis
```

OrderAgent 不访问数据库或 Redis，`place_order` Tool 也不直接执行 SQL 或 Redis 命令。事务、库存判断、原子扣减、回滚和缓存同步全部封装在 OrderService。

### LangGraph 订单条件分支

```mermaid
flowchart TD
    START([START]) --> PROFILE[UserProfile / Product Recall]
    PROFILE --> RERANK[Product Rerank + InventoryAgent]
    RERANK --> FILTER[库存过滤]
    FILTER --> DECISION{PurchaseDecision<br/>confirm?}
    DECISION -->|false / 无订单请求| COPY[MarketingCopyAgent]
    DECISION -->|true| ORDER[OrderAgent]
    ORDER --> MCP[MCP place_order]
    MCP --> SERVICE[OrderService]
    SERVICE --> DB[(SQLite transaction)]
    SERVICE --> REDIS[(Redis inventory:key)]
    ORDER --> COPY
    COPY --> END([END])
```

`PipelineState.order_request` 结构为：

```json
{
  "user_id": "user001",
  "product_id": "P001",
  "quantity": 1,
  "confirm": true
}
```

默认 `confirm=false`。没有购买请求时，条件边直接进入原 MarketingCopyAgent，原推荐流程保持不变；确认购买后才执行 OrderAgent，完成后再回到原营销节点。

### 数据库变化

新增 `orders` 表：

```mermaid
erDiagram
    PRODUCTS ||--o| INVENTORY : "product_id"
    PRODUCTS ||--o{ ORDERS : "product_id"
    PRODUCTS {
        int id PK
        string product_id UK
        string name
        float price
    }
    INVENTORY {
        int id PK
        string product_id FK,UK
        int stock
        datetime updated_time
    }
    ORDERS {
        int id PK
        string order_id UK
        string user_id
        string product_id FK
        int quantity
        string status
        datetime created_time
    }
```

订单状态包括 `PENDING`、`SUCCESS`、`FAILED`。实际成功路径在同一 SQLAlchemy Session 事务内原子扣减库存并写入 `SUCCESS` 订单；库存不足不写订单；Redis 更新失败会抛出业务异常并回滚数据库事务。若 Redis 已更新但数据库提交失败，OrderService 会尝试把缓存补偿回原库存。

### 库存写后读闭环

```text
下单前：SQLite stock=500，Redis inventory:P001=500
  -> place_order quantity=1
  -> SQLite 原子更新 stock=499
  -> Redis SET inventory:P001 499
  -> get_inventory_stock(P001)
下单后：返回 stock=499
```

## 13 后续工程化路线

### Phase 1：Redis 库存

- 已完成 SQLite 数据源、Redis 查询、数据库批量同步、故障 fallback 和自动测试。
- 下一步可增加库存变更事件、幂等版本号、TTL 策略和库存扣减原子脚本。

### Phase 2：Redis 用户 Memory

- 将已有 `FeatureStore` 正式注入 `UserProfileAgent`。
- 设计行为事件写入入口、用户特征更新和冷热数据合并。

### Phase 3：Milvus 向量召回

- 建立商品向量生成、Collection Schema、索引和召回服务。
- 将 `ProductRecAgent.vector_store` 占位替换为真实召回，并保留热门商品 fallback。

### Phase 4：MCP 工具调用

- 已完成库存与商品查询 Tool、订单写 Tool、stdio Client、Query Service 和本地 Service fallback。
- 后续可将 stdio 单次会话升级为常驻 Session，并补充 WMS 权限、幂等、审计和工具结果版本管理。

### Phase 5：生产监控

- 接入 Prometheus 指标、结构化日志采集和链路追踪。
- 监控 Agent 成功率、LLM 延迟、Redis 命中率、fallback 比例和库存同步差异。
- 增加告警、容量测试、灰度发布和故障演练。

## 14 学习源码路线

推荐阅读顺序：

```text
1. main.py
   ↓ 理解 API、全局对象和启动生命周期
2. models/schemas.py
   ↓ 理解请求、响应、商品和 Agent 结果
3. agents/base_agent.py
   ↓ 理解统一执行、重试和 fallback
4. agents/user_profile_agent.py
   agents/product_rec_agent.py
   agents/inventory_agent.py
   agents/order_agent.py
   agents/marketing_copy_agent.py
   ↓ 理解每个业务角色
5. orchestrator/supervisor.py
   ↓ 理解生产示例调用顺序和聚合
6. orchestrator/graph.py
   ↓ 理解 State、Node、Edge 和图流程
7. services/mcp_client.py
   services/inventory_query_service.py
   services/product_query_service.py
   services/order_service.py
   services/redis_inventory.py
   services/inventory_sync.py
   services/feature_store.py
   services/ab_test.py
   services/metrics.py
   ↓ 理解外部能力与横切服务
8. tests/
   ↓ 从断言理解边界行为
```

阅读时应优先看代码实际执行路径，再看模块顶部注释；MCP 商品和库存查询已经接入，Milvus 和真实 WMS 仍未接入。

## 15 面试项目介绍

下面是一段约三分钟、不过度夸大的项目介绍：

> 我参与的是一个基于 FastAPI 的多 Agent 电商推荐系统。它把推荐请求拆成用户画像、商品推荐、库存决策和营销文案四个职责，每个职责由独立 Agent 完成，并通过统一的 Pydantic Schema 交换数据。
>
> 系统提供两种编排方式。主要推荐接口使用 Supervisor，将用户画像和商品粗召回并行执行，随后把推荐重排与库存校验并行执行，最后生成营销文案并聚合响应。另一条接口使用 LangGraph，把请求状态定义为 State，把各阶段定义为 Node，通过 Edge 串起完整流程，主要用于展示状态图式编排。
>
> LLM 层通过 LangChain 的 OpenAI 兼容客户端接入 DeepSeek，用于生成用户画像、商品重排结果和营销文案。所有 Agent 继承同一个 BaseAgent，统一处理重试、耗时统计和异常降级。当前商品与库存运行时优先来自 SQLite，15 个模拟商品只用于数据库初始化和故障 fallback；Milvus 向量检索还只是预留接口。
>
> 库存部分完成了 SQLite 到 Redis 的闭环。应用启动时，InventorySyncService 通过 DatabaseService 读取 inventory 表并写入 `inventory:{product_id}`；InventoryAgent 通过 InventoryQueryService 优先调用 MCP 库存工具，失败时使用本地 RedisInventoryService，最终回退商品对象中的 `product.stock`。数据库和 Redis 都封装在 Service/Repository 层，Agent 不直接连接数据库。
>
> 目前已经完成 FastAPI、Supervisor、LangGraph、DeepSeek 集成、SQLite 商品库存层、Redis 库存读写、MCP 商品/库存工具调用、A/B 分桶、内存指标和自动测试。下一阶段计划包括把现有 FeatureStore 接入用户实时 Memory、接入 Milvus 向量召回、将 MCP 后端替换为真实 WMS，以及补充 Prometheus、链路追踪和生产告警。

## 附录：运行与验证

启动 Redis（Docker 示例）：

```bash
docker run --name ecommerce-redis -p 6379:6379 -d redis:7-alpine
```

检查库存：

```bash
docker exec ecommerce-redis redis-cli GET inventory:P001
```

启动 API：

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

运行测试：

```bash
python -m pytest tests -q
python -m compileall .
python -c "import main; print('MAIN IMPORT OK')"
```

Redis 关闭时，启动日志会出现 `inventory_sync.startup_degraded`，但 FastAPI 仍应完成启动；推荐时 InventoryAgent 会使用 `product.stock`。

## 会话记忆与反馈驱动的在线策略自适应

当前推荐路径共用 SQLite 持久记忆及实验服务。可选 `session_id` 恢复有界近期需求，
FeatureStore 从可信成功订单和有 Schema 的行为入口读取历史，冷启动不再注入示例行为。
实验明确区分固定 A/B 与 Thompson 模式；实际策略为相关性优先或价格优先，仍受库存和硬约束限制。
旧的客户端指定组别 outcome 入口已禁用，改用有效曝光关联的反馈。

详细生命周期、增量迁移、接口、身份限制及无付费调用的演示见
[MEMORY_AND_ONLINE_ADAPTATION.md](MEMORY_AND_ONLINE_ADAPTATION.md)。
这是规则层策略自适应，不是 LLM 自主学习；当前无认证，只适用于本地演示身份模型。
