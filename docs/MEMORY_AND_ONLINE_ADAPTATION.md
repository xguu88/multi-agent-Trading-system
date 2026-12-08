# 会话记忆、用户记忆与在线策略自适应

## 边界与身份

这是反馈驱动的**推荐规则层在线策略自适应**，不是 LLM 权重训练、代码自修改或 Prompt 自动优化。
项目没有认证：`user_id` 是客户端提交的本地演示身份。SQL 按用户/会话隔离，但不能防止身份冒用，
也不能把客户端点击视为防作弊的真实点击。禁止直接公开部署这些接口；正式部署需要认证主体、
服务端曝光签发/交互校验、限流和反作弊。本次没有伪称实现这些安全能力。

## 存储与接入

两条路径均调用 `RecommendationMemory.prepare/complete`，画像 Agent 注入 `PersistentFeatureStore`。
SQLite 使用原 `ECOM_DATABASE_URL`，仅新增 memory/strategy 表，不修改产品、库存和订单表。
`python scripts/init_memory.py` 是独立、可重复的增量迁移，不重新初始化库存。
首次使用会幂等建表，因此旧数据库无需删除或重建。此实现明确只支持现有 SQLite。

Supervisor / Graph → 恢复 session → 画像及同一候选集合 → 策略排序 + 库存检查 →
库存允许集合过滤 → 文案 → 最终 Schema 校验 → 保存摘要 / 记录有效曝光。

| 数据 | 写入/读取 | 隔离、期限与清除 |
|---|---|---|
| 会话 | 推荐结束保存需求、明确偏好、商品 ID/类目/价格；下一请求恢复 | `(user_id,session_id)`；默认 24h、5 条；Prompt 历史最多 2000 字符；没有 session_id 不保存；DELETE 清除 |
| 行为 | `/behavior-events` 保存 view/click/preference；画像读取 SQLite | 用户隔离，默认 30 天；事件接受过去 7 天及最多 60s 未来时钟偏差；读取最多 1000 条，Prompt 近期浏览20项/购买10项 |
| 购买事实 | 只读已有 SUCCESS 订单 | 近7天；客户端行为接口不能写 purchase；清除用户记忆设置读取截止点，但不删除订单业务记录 |
| Redis | 可失败的特征快照 | TTL 至少8天；画像始终从SQLite重建，避免缓存失效竞态；清除失败会明确返回 CACHE_CLEAR_FAILED |
| 实验 | assignment/exposure/feedback/posterior | SQLite持久化；事务串行化原子更新；反馈与分配可重建实例恢复 |

会话仅在 scene 为空或 `homepage` 时继承最近需求；显式当前 scene 不拼接旧条件。
旧历史进入 Prompt 时被明确标为历史；当前需求优先。明确偏好来自 preference 事件，行为来自历史，
其余客户端 context 标为未验证自述。LLM 推断仍是推断，不会被写回成浏览/购买事实。
冷启动输入是空历史，不再注入示例手机、充电器、购买次数或金额。

每次读取/写入会清理过期行为与会话。原 Redis FeatureStore 也改为8天TTL、剪裁7天行为窗口。
清除用户记忆删除行为和全部会话，并屏蔽清除前的订单历史；订单及实验归因审计不删除。
事件去重保留 event_id、用户哈希和载荷哈希的最小回执，防止清除/过期后重放；不进入 Prompt。
这不是包括业务审计的完整隐私删除功能。

## 实验与奖励

- 默认 `ECOM_EXPERIMENT_MODE=fixed`：按用户稳定 50/50 哈希分组，不根据奖励改变既有固定组别。
- `thompson`：Beta(2,2) 先验，默认10%随机探索；其余读取 SQLite 的 alpha/beta 后抽样。
  同一用户同一会话在分配TTL内稳定；无会话每请求新分配；不同模式独立记录。
- 实验 `recommend_rules_v1` 的 control 实际执行 `relevance`（分数优先），treatment_value
  实际执行 `value`（价格优先）。均在现有硬约束过滤后排序，并受同一库存允许集合约束。
  不增加 LLM 调用。ProductRecAgent 单独调用、不传 strategy 时保留原排序路径。
- 返回 `experiment` 的选中策略、降级状态、exposure_id；Agent data 中记录 executed_strategy。
  只有排序成功、非降级、实际策略与分配一致、结果非空且最终结构/库存约束已校验，才写有效曝光。
- `/feedback` 必须提供已有 exposure_id，所属用户和商品必须一致，不能指定组别或奖励数。
  每曝光最多一次二元成功：click 或验证后的 purchase；两者都发生也不会双计成功。
  purchase 要求现有订单 SUCCESS、用户/商品匹配且创建时间在曝光归因窗口内，订单不能重复归因。
  浏览本身不产生奖励；行为写入和曝光反馈是两个不同入口。
- 默认24h归因窗口：未反馈的曝光不会立即计失败；请求前和
  `python scripts/settle_experiments.py` 对到期 pending 曝光幂等结算失败。
  应由运维定期执行该脚本；没有新请求且未执行脚本时，不会自动定时结算。
- 反馈 event_id 幂等，后验计数使用SQL增量更新，SQLite BEGIN IMMEDIATE 防止多实例更新丢失。
  默认每用户每天最多10次成功反馈，仍不等于可靠反作弊；没有保证收益提升。

旧 `/experiments/{id}/outcome?group=...` 返回410，不再接受任意客户端组别改参数。
实验查看接口返回新实验、策略和持久后验；旧内存 ABTestEngine 保留给独立旧测试，不参与生产。

## 降级与兼容

旧推荐请求无需 session_id 仍可使用；响应增加 memory/experiment 元数据。
请求 user_id 限1..64字符，scene至多2000字符；其他已有 Schema/LLM修正和库存过滤保持。
会话/历史读取失败提供空历史并记录降级；会话写入失败不宣称保存。
实验不可用时使用 relevance 固定后备，不记录伪实验曝光；持久写入失败接口返回503。
JSON/参数校验返回422，归因或幂等冲突返回409，错误日志仅记录类别，不记录凭据。
没有捕获所有异常并伪装成功；编程错误仍会暴露。

## 最短安全演示（无真实服务）

在 python 项目目录使用当前环境：

```powershell
python -B -m pytest tests/test_memory_adaptation.py -q -p no:cacheprovider
python -B -m pytest tests/test_memory_adaptation.py -q -p no:cacheprovider -k "actual_api_paths or post_feedback_real_request"
```

测试用临时 SQLite、假 LLM/Redis、受控随机数，实际调用两个 FastAPI 推荐端点：
第一次 `user_id=u, session_id=s, scene=300以内手机，拍照好` 保存摘要；
第二次 Graph 请求 `user_id=u,session_id=s` 不再提交scene，断言 restored_turns=1且旧需求进入画像Prompt。
反馈测试先取得真实记录的 value 组曝光，再向反馈API提交合法点击；重建实验服务后，
新 Graph 推荐读取更新后的后验并在受控条件下改用 value，商品第一名也实际改变。
这验证的是接线、持久化和策略采用，不是现实收益。

## 未验证

没有调用付费LLM、真实Redis/订单/库存；没有验证Redis重启、真实点击可信性、生产进程重启、
长期线上收益或大规模SQLite吞吐。测试中的重建服务及独立引擎访问同一临时文件不等于部署级多进程压测。
SQL事务保障共享本地SQLite文件的原子性；多主机各自数据库文件不会共享后验。
