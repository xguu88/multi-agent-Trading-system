# MCP库存批量查询优化报告

## 1. 优化背景

推荐请求会把多件候选商品交给 InventoryAgent 检查实时库存。Redis 单次 GET 很快，但原实现对每件商品分别调用一次 MCP Tool；当前 MCPClient 每次调用都会启动一个 stdio MCP Server 并建立、关闭 Session，因此通信和进程生命周期成本远高于 Redis 查询本身。

## 2. 当前问题分析

优化前，InventoryAgent 在商品循环中执行单商品查询：

```text
6件商品
  -> 6次 InventoryQueryService.get_stock
  -> 6次 MCP get_inventory_stock
  -> 6次 stdio Server / Session 生命周期
  -> 6次 Redis GET
```

同一台机器、同一请求参数 `num_items=3` 的实测结果：

```yaml
total_checked: 6
inventory_latency_ms: 10792.17
total_latency_ms: 13494.54
```

主要瓶颈是重复启动MCP子进程和stdio Session，而不是库存业务判断。

## 3. 修改文件列表

业务代码：

- `services/redis_inventory.py`
- `mcp_server/inventory_tools.py`
- `mcp_server/server.py`
- `services/inventory_query_service.py`
- `agents/inventory_agent.py`

测试：

- `tests/test_inventory_batch.py`（新增）
- `tests/test_redis_inventory.py`
- `tests/test_database_service.py`

未修改 `main.py`、`orchestrator/`、MCPClient、数据模型、API Schema、OrderService及其他Agent。

## 4. 修改前架构

```text
InventoryAgent
  -> for product
     -> InventoryQueryService.get_stock
     -> MCPClient.call_tool(get_inventory_stock)
     -> MCP Server
     -> RedisInventoryService.get_stock
     -> Redis GET inventory:{product_id}
```

## 5. 修改后架构

```text
InventoryAgent
  -> 收集全部 product_ids
  -> InventoryQueryService.get_batch_stock
  -> MCPClient.call_tool(get_inventory_batch_stock)（一次）
  -> MCP Server
  -> RedisInventoryService.get_batch_stock
  -> Redis Pipeline（一次execute）
  -> 返回全部库存
  -> 沿用原库存过滤、告警和限购判断
```

## 6. MCP批量调用流程

新增MCP Tool：

```text
get_inventory_batch_stock(product_ids: list[str])
```

输入：

```json
{"product_ids": ["P001", "P002", "P003"]}
```

输出：

```json
{"stocks": {"P001": 499, "P002": 300, "P003": 1000}}
```

原 `get_inventory_stock(product_id)` 完整保留，订单及其他单商品场景不受影响。批量Tool只调用 RedisInventoryService和DatabaseService，不直接操作Redis或执行SQL。

## 7. Redis Pipeline流程

```text
pipeline(transaction=False)
  -> GET inventory:P001
  -> GET inventory:P002
  -> GET inventory:P003
  -> ...
  -> await pipeline.execute()
  -> 按product_id映射结果
```

多个GET命令仍使用原 `inventory:{product_id}` Key格式，但通过一次pipeline网络批次完成。不存在的Key映射为 `None`；Redis整体异常返回 `None` 并记录warning、触发原短时熔断。

## 8. Fallback策略

```text
第一层：MCP get_inventory_batch_stock
  -> Redis Pipeline
  -> Redis缺失Key时沿用MCP Tool的SQLite fallback

MCP通信失败：
  -> 本地 RedisInventoryService.get_batch_stock

本地Redis失败或Key仍缺失：
  -> InventoryAgent使用对应 product.stock
```

MCP或Redis故障不会导致InventoryAgent失败。原库存过滤、低库存阈值、限购规则、InventoryResult结构全部保持不变。

## 9. 测试结果

```text
python -m compileall .                 PASS
python -m pytest tests -q              47 passed
python -c "import main; ..."           MAIN IMPORT OK
```

新增测试覆盖：

- 三商品批量库存正确返回。
- 只创建一次pipeline、只执行一次execute。
- Redis Key缺失返回None。
- Redis故障返回None且不抛异常。
- MCP失败后降级到本地批量Redis。
- MCP Tool保留SQLite缺失库存fallback。
- InventoryAgent对多件商品只调用一次批量查询。
- MCP Server正确注册批量Tool。

真实stdio MCP结果：

```text
{"stocks": {"P001": 499, "P002": 300, "P003": 1000}}
```

## 10. 性能对比

相同接口、相同 `num_items=3`、相同 `total_checked=6`：

```yaml
Before:
  inventory_latency_ms: 10792.17
  total_latency_ms: 13494.54
  mcp_tool_calls: 6

After:
  inventory_latency_ms: 1856.32
  total_latency_ms: 4743.54
  mcp_tool_calls: 1
```

结果：

- Inventory耗时减少82.8%，约提升5.8倍。
- 总耗时观测值减少64.9%，约提升2.85倍。
- MCP调用次数由6次降为1次。
- Redis访问由6次独立GET网络往返改为1次Pipeline execute。

Inventory路径不调用LLM，因此Inventory耗时可直接用于评估本次优化。两次进程日志显示基线模型为 `deepseek-chat`、复测模型为 `deepseek-v4-flash`（运行期间外部配置发生变化），所以总耗时仅作为端到端观测值，不将其全部归因于库存批量化。

## 11. 后续优化建议

1. MCPClient改为应用生命周期内复用常驻Session，可继续消除每次Tool调用约1.8秒的stdio冷启动成本。
2. 为批量Tool增加调用数、商品数、Redis命中率和fallback比例指标。
3. 商品规模显著增大后，可按固定上限分批，避免单次Tool响应过大。
4. 可评估Redis MGET；当前Pipeline实现遵循本次要求，并保留未来替换空间。
