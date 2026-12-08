# 数据库初始化安全操作（I-12）

所有命令从 `python` 目录执行，使用 `multi-agent-ecom`。下列路径是**经操作者批准的隔离资源示例**，不是当前业务数据库；父目录须事先存在。不要将示例替换成生产库做演示，也不要根据文件名判断隔离性。

## 1. 新开发库：只建 Schema

前提：明确指定新开发数据库或已备份、获准追加表的目标。

```powershell
conda run -n multi-agent-ecom python scripts/init_database.py schema --database-url "sqlite+aiosqlite:///C:/approved-isolated/new-demo.db"
```

默认操作（省略 `schema`）同样只创建缺失的 products、inventory、orders 表，不写商品、不改库存。不指定 URL 时读取原 ECOM_DATABASE_URL，因此运维仍应显式指定获准目标。`create_all` 不是通用 migration：不升级已有列、索引或约束。该 CLI 不创建订单幂等表。

## 2. 演示商品：显式授权 + 实际空库

仅限授权隔离 SQLite。必须在记忆初始化之前执行；任何已有数据表含记录，包括订单、receipt、用户记忆、实验后验或自定义业务表，都会拒绝填充。

```powershell
conda run -n multi-agent-ecom python scripts/init_database.py seed-demo --database-url "sqlite+aiosqlite:///C:/approved-isolated/new-demo.db" --confirm-isolated-demo
```

数据库全空才插入 MOCK；再次执行拒绝，绝不将库存恢复为示例值。确认参数是操作者声明，不是环境隔离的自动证明；不依赖环境名或 user_id/API Token。没有 force/reset/upsert 参数。需要重建演示环境时另建一个获准的新库，本轮不提供清空或覆盖命令。

底层 `seed_products(..., allow_demo_seed=True)` 也是显式、空库、SQLite-only；在 BEGIN IMMEDIATE 锁内检查所有表，再原子提交商品和库存。正常业务更新不得使用这个方法。旧依赖 upsert 的调用方须改用专门业务流程，不能通过反复 seed 更新库存。

## 3. 记忆初始化：独立入口

前提：操作者确认目标为获准 SQLite，备份和停止写入策略已评估。下面设置只影响当前 PowerShell 的进程环境；其他服务启动前恢复其正确配置。

```powershell
$env:ECOM_DATABASE_URL = "sqlite+aiosqlite:///C:/approved-isolated/new-demo.db"
conda run -n multi-agent-ecom python scripts/init_memory.py
```

仅 IF NOT EXISTS 追加 memory/strategy 表，并 INSERT OR IGNORE 初始后验；已有记忆和 alpha/beta 不被重置，不创建商品库存。不是一般列结构升级机制。

## 4. 订单幂等迁移：独立、人工批准

前提：I-08 要求的备份、停止写入及人工批准已完成。仅对获准目标运行；不将 init_database 当作迁移替代。

```powershell
$env:ECOM_DATABASE_URL = "sqlite+aiosqlite:///C:/approved-isolated/new-demo.db"
conda run -n multi-agent-ecom python scripts/migrate_order_idempotency.py
```

只追加 order_idempotency，验证其字段、主键和 order_id 唯一约束。没有重设旧订单、回填虚构 receipt 或 seed。实际订单 API 仍须 I-01 Bearer 和 I-08 Idempotency-Key。

## 5. 兼容性与风险

- 旧 `init_database.py` 自动写 15 个演示商品的行为已取消；输出计数表示**本次新增**，Schema-only 为 0，不是目录实际商品总数。
- 初始化失败向上抛出，不忽略错误继续 seed；插入错误或并发非空检查失败均回滚。SQLite DDL 不保证所有表创建可整体回滚，失败可能留下空表，检查后可重复 schema 操作，但不会部分覆盖已有商品。
- schema 初始化和迁移是运维权限操作；HTTP 身份认证不能保护本机脚本。最低数据库权限、备份恢复、真实跨进程和磁盘故障仍需部署验收。
- 不输出完整数据库 URL，避免泄露连接凭据；未提供真实库执行、危险覆盖或生产压测示例。
