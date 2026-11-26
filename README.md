# 展柜抽屉滑轨返测分诊

小型传统机器学习后端。分组留出随机森林、分类误差和阈值。提供台账校验与导入、参数校验与同步计算、结果复核和 CSV 导出。完整业务口径见 [BUSINESS.md](BUSINESS.md)。

## 本地运行

```sh
docker compose up -d --build --wait
curl -fsS http://127.0.0.1:19343/api/health
curl -fsS http://127.0.0.1:19343/api/spec
```

API 默认监听 `127.0.0.1:19343`。接口文档在 `/api/docs`，机器可读规范在 `/api/openapi.json`。数据保存在 SQLite 具名卷中，`docker compose down` 后仍可使用。服务首次启动会装载模拟业务数据。

| 本地演示账号 | 口令 | 权限 |
|---|---|---|
| `analyst@demo.local` | `Demo-2611!` | 导入数据、运行计算、核对结果 |
| `admin@demo.local` | `Demo-2611!` | 分析员权限及结果复核 |
| `viewer@demo.local` | `Demo-2611!` | 查阅来源、已批准的结果并导出 CSV |

## API 工作流

1. `POST /api/auth/login` 接收带 `email`、`password` 的 JSON。后续业务请求通过 `Authorization: Bearer <access_token>` 鉴权。
2. `GET /api/spec` 查看 CSV 列、参数和结果口径。`GET /api/datasets` 查找演示台账，或用 `POST /api/datasets` 提交带 `name`、`csv` 的 JSON。
3. `POST /api/runs` 提交 `dataset_id`、`label` 和可选的 `settings`。响应包含运行 ID 及最终状态。`GET /api/runs/{id}` 返回业务指标、表格或失败原因。
4. 负责人调用 `POST /api/runs/{id}/review`，提交 `decision`（`approved` 或 `rejected`）和 `note`。批准后可通过 `GET /api/runs/{id}/export/{table_key}` 下载业务表。表名和字段从运行结果取得。

## 测力计校准待核交班

校准未核定期间，每个留出批次（段）的推入力测读有两种候选偏差，同段总成共用同一种。系统沿用运行已冻结的随机森林和验证阈值，仅对推入力施加候选偏差后重新评分，按各段偏差搭配重排返测顺序。运行设置中可用 `force_bias_option_a`、`force_bias_option_b` 指定两种候选偏差（N，默认 -1.0 和 1.0，步进 0.1，二者不可相等）。

1. `GET /api/runs/{id}/calibration` 建立或查看校准交班：列出全部 `2^段数` 种搭配、被校准记录排除的搭配、各搭配返测排序、共同前缀长度和下一批可发件。
2. `POST /api/runs/{id}/calibration/dispatches` 发单。只发各可行搭配排序完全相同的共同前缀件，遇到分歧即停；补发接在已发件之后，序号连续、不重复。请求可带 `idempotency_key`，同键重试原样返回历史发单，不重复建单。
3. `POST /api/runs/{id}/calibration/records` 登记晚到的校准记录（`segment_id`、`confirmed_option` 为 `a`/`b`、`note`），只排除与核定不符的搭配；同段重复结论返回 409，冲突结论被拒绝。
4. `GET /api/runs/{id}/calibration/dispatches/export` 下载发单依据对账 CSV，每单发单时的冻结阈值、可行搭配、幂等键和逐件采用的候选偏差均可核对。viewer 仅在运行获批后可查看和导出。

校准登记与交班发单在同一进程锁与数据库事务内互斥，保证一次发单只使用一套校准依据。

## 代码与配置

- `backend/src/domain` 实现数据规范、模拟样本和业务算法。
- `backend/src/services` 与 `backend/src/models` 实现台账、计算、用户权限和复核记录。
- `backend/src/routes`、`schemas` 和 `controllers` 提供 FastAPI 接口与输入输出约束。
- `backend/migrations` 和 `backend/scripts` 提供 SQLite 初始化和可重复执行的演示数据装载。

可在 `.env` 中配置 `BACKEND_PORT`、`SEED_DEMO` 和 `JWT_SECRET`。演示账号、默认签名密钥及模拟台账用于本地验证。启用演示数据也可执行 `docker compose exec -T backend python -m scripts.seed_demo`。
