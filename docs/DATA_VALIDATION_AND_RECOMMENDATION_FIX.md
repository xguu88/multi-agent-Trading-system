# 数据校验与推荐依赖修复

实施日期：2026-10-08。本次沿用 FastAPI、Supervisor、LangGraph、MCP、SQLite 和 Redis；未更换数据库/框架。现存源码无 AGENTS.md。未调用付费 LLM、启动真实服务或执行真实订单/库存写入。

## 推荐依赖

两条路径共用以下规则：

1. 用户画像与初次召回并行，得到固定候选快照。
2. 将该候选列表传给 ProductRecAgent 的 `candidates` 参数；排序与批量库存查询并行。排序只重排/过滤快照，不再次召回。
3. 排序返回全部候选的优先顺序。最终选择由 `select_products` 从候选集合与库存允许 ID 的交集选择、顺序去重、截断；补足也只能使用同一已查库存集合。
4. 交集为空返回空列表；数量不足返回较少商品。没有重新返回未确认的 ranked 商品分支。
5. 两条路径都在 `build_response` 构造 RecommendationResponse，校验商品唯一、文案 ID 关系及库存允许集合。Graph 拓扑和订单分支保留；仅增加最终 response 状态字段。

## 校验边界与兼容性

| 边界 | 规则 | 兼容性取舍 |
|---|---|---|
| 推荐入参 | num_items 1～20；现有目录小，上限约束响应与下游召回工作量 | 默认仍10，数字字符串仍允许Pydantic转换 |
| UserProfile | 有限、非负、有序价格区间；RFM仅recency/frequency/monetary为0～1 | 三项规范化语义来自真实FeatureStore._compute_rfm和生产prompt；未知扩展指标不猜测范围 |
| Product | price/stock非负，price/score有限 | 不把score限定0～1，保留现有百点级规则/语义打分；保留既有数值转换 |
| LLM画像 | 明确要求segments/categories/price_range结构，再构造UserProfile | 未知segments不再静默丢弃，缺必要结构不再直接视为成功 |
| LLM排序 | JSON字符串ID数组、候选归属、顺序去重 | dict顶层、数字ID、未知ID均拒绝；合法重复ID按首次顺序去重 |
| LLM文案 | product_id/copy严格字符串、去空白非空、唯一且准确覆盖最终商品 | API仍使用list[dict]，内部MarketingCopy校验后转回相同字段结构；扩展字段按默认ignore处理 |
| MCP工具 | 由明确入参注解发布schema；明确返回模型/list[Product]；Client再次检查 | ID/库存严格，避免bool、分数库存或数值ID隐式转换；搜索数值参数保留转换。兼容SDK的result包装与旧stocks无sources结构 |
| MCP商品解析 | 带索引的ValidationError诊断，整批拒绝后走Repository | 不再静默丢弃坏商品；合法空列表仍是合法结果 |
| 最终响应 | 两条API共用RecommendationResponse和关系约束 | Graph新增agent_results/timestamp；未初始化Graph改503；重新检查模型修改后的商品值 |

未全局启用strict=True或extra=forbid。TypedDict状态仍不自行校验，最终模型构造是必经边界。不同商品排序score不代表概率。

## 库存来源与状态

MCP库存工具在原stocks格式上增加sources，并使用与Agent一致的Redis配置。QueryService保留旧get_batch_stock接口，增加每次调用独立的get_batch_stock_details，避免用共享可变属性存储请求来源。

- `confirmed_in_stock / database`：本次数据库查询得到正库存，只代表查询时点，不是库存预留。
- `degraded_in_stock / redis`：缓存库存；不宣传为数据库实时确认。
- `degraded_in_stock / product_stock`：查询不可用时，保留既有正product.stock快照策略。
- `degraded_in_stock / mcp_unspecified`：旧工具未提供来源；保守按降级处理。
- `out_of_stock`：查询明确为0，排除。
- `unknown`：无有效查询值且无可用正快照，或返回声明unknown的来源，排除。

来源状态在InventoryResult.stock_states及data.stock_states中保留，后者保证现有agent_results的基类序列化也能展示。库存规则正常完成可success=True且degraded=True；生成任务fallback则success=False、degraded=True。

## 生成错误与有限修正

`generate_validated`：调用→JSON解析→结构/字段校验→ID等业务校验。失败分类为LLM_JSON_ERROR、LLM_SCHEMA_ERROR、LLM_BUSINESS_ERROR；外部服务错误为LLM_EXTERNAL_ERROR。首次校验失败且剩余Agent预算至少1秒时，最多追加一次修正；反馈只含简短字段/错误类型，不含完整校验trace或被拒绝值。总期限继续覆盖第二次调用。

三条生成任务现在由修正流程独占重试：BaseAgent总尝试1，SDK max_retries=0，最多2次生成；外部服务失败不触发校验修正。保留已有Token预算、thinking配置及Profile/Marketing HTTP超时。旧Settings.llm_max_retries仍可用于诊断代码，不能再当作三个生产生成Client的有效重试值。

修正仍失败/预算不足：画像返回标记的默认画像或None；文案返回标记的空列表；排序返回标记的候选原顺序。generation_attempts记录调用次数，正常生成仍保留raw_analysis/raw_response。程序错误不由该流程捕获成正常空输出；BaseAgent记录INTERNAL_ERROR并返回可识别失败。BaseAgent日志与错误计数同步区分返回success=False，而不再一律记录agent.success。

订单没有接入生成修正流程。OrderAgent总尝试1，MCP禁止place_order传输重放；对工具返回Schema及商品/数量关系检查只标记失败，不重下单。无效订单响应映射503，不误判为用户quantity非法422。未改动OrderService事务、数据库表或Redis key。

## 验证与限制

测试使用假LLM、假MCP、内存MCP协议、临时SQLite/Chroma和确定性encoder。HTTP测试不运行应用lifespan，避免启动真实库存同步。

必要的兼容调整仅涉及旧ToolCallEvaluator的健康模型访问和假库存payload补全product_id，不修改dataset或降低门禁。Windows沙箱拒绝pytest生成的0700临时目录；使用独立工作区临时目录并在获准的非沙箱测试进程验证。

最终结果：全套 `pytest tests -q -p no:cacheprovider --basetemp <独立临时目录>` **167 passed**（36.00秒）；其中新增针对性测试33项，持久MCP测试新增订单禁止重放1项。147个Python文件语法编译检查通过；inventory_query_service、agents和main均正常导入（MAIN_IMPORT_OK）。最后一次测试前后ecommerce.db的SHA256一致。未运行付费LLM或真实HTTP服务E2E，因此不报告新的实网延迟、业务Benchmark成绩。

## 修改文件

新增：models/tool_schemas.py、services/llm_validation.py、services/recommendation_validation.py、tests/test_validation_and_dependencies.py、本说明。

修改：models/schemas.py；agents/base_agent.py、user_profile_agent.py、product_rec_agent.py、inventory_agent.py、marketing_copy_agent.py、order_agent.py；services/inventory_query_service.py、product_query_service.py、mcp_client.py；mcp_server/server.py、inventory_tools.py；orchestrator/supervisor.py、graph.py；main.py；routers/orders.py；evaluation/evaluators/tool_call_evaluator.py；tests/test_llm_timeout_retry_policy.py、test_mcp_inventory.py、test_inventory_batch.py、test_mcp_client_persistent_session.py。

剩余限制：本次不验证DeepSeek实网质量/延迟、Docker Redis、真实订单交易；product.stock允许按既有策略降级，可能陈旧。候选仍沿用现有MOCK/SEMANTIC补入策略，不保证每个候选存在于数据库。Schema/ID关系/禁用词处理不等于文案事实核查。订单响应丢失、超时后在途执行及SQLite/Redis跨存储一致性仍需要独立幂等/对账设计，本次没有声称解决这些问题。
