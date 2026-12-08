# 电商 Agent 环境说明

## 基础环境

此前打包验证使用 Windows、Conda Python 3.12.13。原 Dockerfile 采用 Linux Python 3.12。CLI 和规则路径使用 CPU。

```shell
conda create -n ecommerce-agent python=3.12 -y
conda activate ecommerce-agent
python -m pip install -r requirements.txt
python -m pip check
```

如果用户级 pip 包覆盖 Conda 包，PowerShell 中设 `$env:PYTHONNOUSERSITE='1'` 后再次执行 `python -m pip check`。测试安装 `python -m pip install pytest==9.1.1`。Chroma/向量测试可另装 `chromadb==1.5.9` 和 `sentence-transformers==5.7.0`，两者来自现有环境。该语义入口使用 CPU 编码，PyTorch 由 Sentence Transformers 引入。可选语义环境中的 Torch 版本为 2.13.0。

## 离线运行和 HTTP

以下命令在项目根运行。CLI 不需要配置 `.env`。

```shell
python -m scripts.run_workflow_demo --query "推荐3000元以内的拍照手机" --top-k 2
```

完整 API 会在导入时创建业务 Agent，因此需配置 LLM 客户端。只查看本地 `/workflow/chat` 或 `/health` 时，可在单独终端用下面的合成值初始化客户端。环回地址的端口 1 不提供 LLM 服务，勿用这些值调用业务推荐和真实营销接口。

```powershell
$env:ECOM_LLM_API_KEY = 'synthetic-offline-demo'
$env:ECOM_LLM_BASE_URL = 'http://127.0.0.1:1'
$env:ECOM_REDIS_HOST = '127.0.0.1'
$env:ECOM_REDIS_PORT = '1'
$env:ECOM_REDIS_URL = 'redis://127.0.0.1:1/0'
$env:ECOM_RAG_ENABLED = 'false'
$env:ECOM_MCP_ENABLED = 'false'
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```powershell
Invoke-RestMethod 'http://127.0.0.1:8000/health'
Invoke-RestMethod 'http://127.0.0.1:8000/workflow/chat' -Method Post -ContentType 'application/json; charset=utf-8' -Body '{"query":"推荐3000元以内的拍照手机"}'
```

## 业务接入

将 `.env.example` 复制为 `.env`，按授权环境填写。环境变量优先于 `.env`，打开新终端再配置真实服务。

| 变量 | 用途 |
| --- | --- |
| `ECOM_LLM_API_KEY`、`ECOM_LLM_BASE_URL`、`ECOM_LLM_MODEL` | OpenAI 兼容模型服务。模板默认 DeepSeek，按实际账户可用模型配置。 |
| `ECOM_DATABASE_URL` | 默认异步 SQLite。初始化 Schema 使用 `python -m scripts.init_database schema`。数据库初始化细节见 [原项目说明](docs/DATABASE_INITIALIZATION_SAFETY.md)。 |
| `ECOM_REDIS_URL`、`ECOM_REDIS_HOST`、`ECOM_REDIS_PORT`、`ECOM_REDIS_DB` | 使 URL 和拆分参数指向同一 Redis。用于特征、缓存与库存相关读写。 |
| `ECOM_MCP_ENABLED`、`ECOM_MCP_SERVER_PATH` | 启用 stdio 会话，默认脚本为 `mcp_server/server.py`。子进程需要同一 Python 环境与授权数据源。 |
| `ECOM_AUTH_CREDENTIALS` | 业务 HTTP 使用自备 Bearer Token。配置 JSON 数组，记录 `token_sha256`、`user_id`、`roles`、`expires_at`。默认空数组时私有 API 拒绝访问。 |
| `ECOM_RAG_ENABLED`、`ECOM_RAG_INDEX_PATH`、`ECOM_RAG_EMBEDDING_MODEL` | 可选 Chroma 索引和本地 BGE 模型。默认模型 ID 为 `BAAI/bge-small-zh-v1.5`。可自行获取模型后把变量指向本地模型目录。 |

准备自己的商品元数据并初始化数据库后，可检查 `python -m scripts.build_product_vector_index --help` 并在指定数据库上构建索引。演示商品由本地 fixture 提供。若需向隔离 SQLite 导入原代码内的合成样本，使用 `python -m scripts.init_database seed-demo --database-url sqlite+aiosqlite:///./isolated-demo.db --confirm-isolated-demo`。

## 测试

```shell
python -m pytest -p no:cacheprovider -q tests/test_query_parser.py tests/test_query_normalizer.py tests/test_planner_agent.py tests/test_product_catalog_adapter.py tests/test_product_retrieval_service.py tests/test_product_ranking_service.py tests/test_workflow_demo.py tests/test_workflow_chat_http.py tests/test_workflow_runtime_factory.py tests/test_workflow_response_guard.py tests/test_workflow_trace.py tests/test_real_runtime_adapter.py tests/test_real_runtime_e2e.py tests/test_memory_context.py tests/test_agent_evaluation_framework.py -k "not dataset_distribution_and_saved_evidence"
```

完整评估与部分历史回归测试读取 `evaluation/datasets/` 或历史证据。评估入口见 `python -m scripts.run_evaluation --help`，合成基准生成器见 `scripts/build_benchmark_datasets.py`。各脚本需要的数据以其路径、Schema 及 [评估说明](docs/AGENT_EVALUATION_SYSTEM_CN.md) 为准。真实 Redis、远程 LLM、商用商品数据和真实语义模型需要独立联调。

此前打包验证中，上述核心批次 426 项通过，1 项因依赖历史评估数据而排除。另有 78 项数据库初始化、记忆缓存失效和库存切换校验通过。CLI 完成工作流，进程内 ASGI 的 `/health` 和 `/workflow/chat` 均返回 HTTP 200。本次四项目整理未运行测试。

