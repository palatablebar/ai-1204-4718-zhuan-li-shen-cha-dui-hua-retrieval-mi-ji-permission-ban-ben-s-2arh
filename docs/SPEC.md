# 系统契约与架构规范 (`SPEC.md`)

## 1. 模块依赖拓扑（严格有向无环图 DAG）

跨模块引用仅允许访问目标模块的 `__init__.py`、`contracts.py` 或 `service.py`，禁止穿透私有算法实现文件。

```text
core/vault_db.py (SQLite WAL 持久层)
 ├── acl_pre_filter (M3)
 ├── version_invalidator (M5)
 ├── clause_chunker (M1, 无跨模块依赖)
 ├── turn_rewriter (M2, 无跨模块依赖)
 ├── hybrid_locator (M4) -> M1, M3, M5, core/vault_db
 ├── citation_grounder (M6) -> M4
 └── rag_tribunal (M7) -> M1, M2, M3, M4, M5, M6, core/vault_db
```

## 2. SQLite WAL 数据字典

持久化层位于 `src/patent_rag_vault/core/vault_db.py`，磁盘模式默认启用 `PRAGMA journal_mode = WAL` 与 `PRAGMA foreign_keys = ON`。

| 数据表 | 主键 | 核心字段与用途 |
| --- | --- | --- |
| `state_epochs` | `scope` | 维护全局单调递增的 `acl_epoch` 与 `version_epoch`，用于跨模块失效传播与缓存新鲜度核验 |
| `patent_documents` | `doc_id` | 专利申请号、标题、IPC 分类号、归属审查部组 `department_code`、密级 `security_level` (0..3) |
| `patent_editions` | `edition_id` | 公开版/实审修订版正文、半开生效窗 `[effective_from, effective_until)`、状态、`lock_version`、SHA-256 摘要 |
| `examiner_acl_grants` | `grant_id` | 审查员唯一授权记录：审查部组、最高可阅密级、IPC 许可前缀列表、有效标志与乐观锁 `lock_version` |
| `invalidation_tombstones` | `tombstone_id` | 记录每次版本注册、修订、作废及 ACL 撤回的审计墓碑与对应 epoch |
| `retrieval_cache` | `cache_key` | 按 `examiner_id + query_hash + acl_epoch + version_epoch + config_digest` 存储检索快照 |
| `tribunal_docket` | `receipt_id` | 持久化每轮审查提问的改写文本、ACL 拦截清单、引用 Offset 列表、校准置信度与答复状态 |

## 3. 跨模块状态传播协议

1. **ACL 权限撤回/变更**：`acl_pre_filter` 校验 `expected_lock_version` -> 原子更新 `examiner_acl_grants` 并将 `lock_version + 1` -> 递增 `acl_epoch` -> 写入 `ACL_GRANT` 墓碑 -> 清除该审查员旧 epoch 的 `retrieval_cache`。
2. **专利版本失效/修订**：`version_invalidator` 校验生效窗无重叠与 `expected_lock_version` -> 原子更新 `patent_editions` -> 递增 `version_epoch` -> 写入 `EDITION_*` 墓碑 -> 清除旧 `version_epoch` 的 `retrieval_cache`。
3. **检索阶段二次防御**：`hybrid_locator` 在读取缓存时，不仅检查缓存行 `(acl_epoch, version_epoch)` 是否与当前数据库一致，还检查缓存命中片段的 `doc_id` 与 `edition_id` 是否全部位于当次实时 ACL 许可且生效的版本集合中；若出现任意偏差，立即标记 `cache_status="STALE_REJECTED"`，删除陈旧缓存并重新检索计算。

## 4. 关键算法与数学约束

- **精确字符级 Offset 切分**：所有条款与句级跨度 `[char_start, char_end)` 直接在原始 Python 字符串 Unicode 码位空间上计算，检索折叠（全角转半角、化学上下标映射）仅写入独立字段 `normalized_search_text`，确保 `raw_text[char_start:char_end] == verbatim_text` 恒成立。
- **异构尺度不变融合**：BM25 分数与稀疏向量余弦相似度先分别排序得到排名 $r_{\text{lex}}$ 与 $r_{\text{vec}}$，再组合倒数排名融合与经验分位数：
  $$S = (1 - \alpha)\left(\frac{w_l}{k + r_{\text{lex}}} + \frac{w_v}{k + r_{\text{vec}}}\right) + \alpha\left(w_l\left(1 - \frac{r_{\text{lex}}-1}{N}\right) + w_v\left(1 - \frac{r_{\text{vec}}-1}{N}\right)\right)$$
  正数倍缩放任一路径分数不改变排序与融合分。
- **温度缩放校准与拒答**：对原始支撑对数几率 $z$ 拟合最优标量温度 $T > 0$，输出校准概率 $p = \sigma(z / T)$ 以降低 NLL 与 ECE；当无授权有效证据、$p < \tau_{\text{conf}}$ 或技术词覆盖率低于 $\tau_{\text{cov}}$ 时显式拒答。
- **主从权项溯源与折扣父权桥接（TRAP-55）**：M1 在原始码位空间解析权利要求引用（`根据权利要求N所述`、`1、2或3` 枚举、`1至3` 范围、全角数字、`according to claim N`），构建确定性主从图 `ClaimLineageMap`（直接父权、根独立主权项、祖先闭包），并为每个从属块挂载 `ClaimLineageAnchor`（指向父权首个规范块的 `[char_start, char_end)` 与逐字摘录）。**禁止把父权全文并入从属块的 `verbatim_text` / `normalized_search_text`**：从属块自身 BM25 长度归一与 TF-IDF 统计保持不变；M4 仅在排名信号上叠加折扣桥接 $S_{\text{lex}} = \text{BM25}_{\text{self}} + w_l \sum_{a \in \text{anc}} \text{BM25}_a$、$S_{\text{vec}} = \cos_{\text{self}} + w_l \max_{a \in \text{anc}} \cos_a$（默认 $w_l=0.35$，可由 `retrieval.lineage_bridge_weight` 关闭），融合仍只使用各路严格排名，TRAP-50 尺度不变性不变。M6 的词项覆盖证据窗为 `calibration.evidence_context_chunks`（默认 6，替代硬编码 `hits[:3]`），并把祖先锚点摘录并入证据词元；引证先按 `max_citations` 取配额内主引证，再为从属主引证强制追加去重后的主从伴随锚点，每条伴随引证重新执行 `raw[start:end] == excerpt` 核验。因此 `max_citations=1` 时答复仍包含完整 `从属→直接父→独立主权` 链（回执 `citations[].lineage_role` 与 `lineage_links` 暴露该结构）。

## 5. HTTP API 路由契约

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 返回服务存活状态、SQLite WAL 模式及当前 `acl_epoch` / `version_epoch` |
| `GET` | `/routes` | 返回完整 API 路由清单 |
| `GET` | `/api/audit` | 返回台账合规统计摘要（拒答率、缓存命中/陈旧拦截数、Offset 核验通过率） |
| `GET` | `/api/editions` | 返回所有专利版本元数据与当前乐观锁版本号 |
| `GET` | `/api/tombstones` | 返回版本与权限失效墓碑流水 |
| `POST` | `/api/ask` | 单条多轮审查提问与溯源答复 |
| `POST` | `/api/ask/batch` | 批量多轮审查提问（严格保证与单条调用一致） |
| `POST` | `/api/editions/register` | 注册新专利版本（生效窗重叠返回 `409 WINDOW_OVERLAP_CONFLICT`） |
| `POST` | `/api/editions/invalidate` | 作废/撤回专利版本（乐观锁冲突返回 `409 OPTIMISTIC_LOCK_CONFLICT`） |
| `POST` | `/api/acl/revoke` | 撤回审查员权限（乐观锁冲突返回 `409 OPTIMISTIC_LOCK_CONFLICT`） |
