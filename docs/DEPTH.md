# 工程深度与模块验收登记

- 项目名称：专利审查对话检索与密级权限版本失效核验引擎（`patent_rag_vault`）
- 领域：AI/ML - 搜索与推荐
- 规模：精简
- 形态：纯后端（CLI / HTTP API，零第三方依赖，Python 3.11 标准库 + SQLite WAL）
- 主业务对象：审查员多轮专利提问 -> 密级权限裁剪片段与版本有效溯源答复

## 功能模块

| 编号 | 模块名称 | 核心职责 | 核心文件 | 独立测试 |
| --- | --- | --- | --- | --- |
| M1 | 专利条款分块 (`clause_chunker`) | 权利要求/说明书结构化分块，保留全角符号与化学式原文精确字符级 Offset `[start, end)` | `src/patent_rag_vault/clause_chunker/contracts.py`, `src/patent_rag_vault/clause_chunker/parser.py`, `src/patent_rag_vault/clause_chunker/service.py` | `tests/test_clause_chunker.py` |
| M2 | 多轮对话改写 (`turn_rewriter`) | 审查员多轮指代消解与 IPC 主题改写，无状态保证单条与批量结果严格一致 | `src/patent_rag_vault/turn_rewriter/contracts.py`, `src/patent_rag_vault/turn_rewriter/resolver.py`, `src/patent_rag_vault/turn_rewriter/service.py` | `tests/test_turn_rewriter.py` |
| M3 | 密级权限前置过滤 (`acl_pre_filter`) | 检索前强制密级/审查部组/IPC 行级裁剪、乐观锁权限变更与缓存失效传播 | `src/patent_rag_vault/acl_pre_filter/contracts.py`, `src/patent_rag_vault/acl_pre_filter/clearance_gate.py`, `src/patent_rag_vault/acl_pre_filter/service.py` | `tests/test_acl_pre_filter.py` |
| M4 | 混合检索排序 (`hybrid_locator`) | BM25 与稀疏技术特征向量双路检索、尺度不变 RRF/分位数融合、空结果安全指标与 epoch 缓存校验 | `src/patent_rag_vault/hybrid_locator/contracts.py`, `src/patent_rag_vault/hybrid_locator/ranker.py`, `src/patent_rag_vault/hybrid_locator/service.py` | `tests/test_hybrid_locator.py` |
| M5 | 版本失效核验 (`version_invalidator`) | 专利版本半开生效窗重叠检测、乐观锁修订/撤回、失效版本实时拦截与缓存作废 | `src/patent_rag_vault/version_invalidator/contracts.py`, `src/patent_rag_vault/version_invalidator/edition_ledger.py`, `src/patent_rag_vault/version_invalidator/service.py` | `tests/test_version_invalidator.py` |
| M6 | 溯源校准拒答 (`citation_grounder`) | 证据支撑度温度缩放校准降低 ECE、逐句原文字符级 Offset 核验与 OOD/无依据显式拒答 | `src/patent_rag_vault/citation_grounder/contracts.py`, `src/patent_rag_vault/citation_grounder/calibrator.py`, `src/patent_rag_vault/citation_grounder/service.py` | `tests/test_citation_grounder.py` |
| M7 | 审查检索台账 (`rag_tribunal`) | 六阶段对话检索编排、跨模块状态传播记录与 SQLite WAL 可复核审查答复台账 | `src/patent_rag_vault/rag_tribunal/contracts.py`, `src/patent_rag_vault/rag_tribunal/docket.py`, `src/patent_rag_vault/rag_tribunal/service.py` | `tests/test_rag_tribunal.py` |

## 陷阱登记

| 编号 | 陷阱描述 | 处理策略 | 处理位置 | 测试 |
| --- | --- | --- | --- | --- |
| TRAP-25 | 专利修订版本生效时间窗重叠检测与冲突标记 | 使用半开区间 `[effective_from, effective_until)` 判定交集，拒绝未关闭前序生效窗的重叠注册，允许边界相接替换 | `src/patent_rag_vault/version_invalidator/edition_ledger.py`, `src/patent_rag_vault/version_invalidator/service.py` | `tests/test_version_invalidator.py::TestVersionInvalidator::test_overlapping_effective_window_raises_conflict` |
| TRAP-26 | 专利版本失效标记与 ACL 更新采用乐观锁版本号，拒绝陈旧提交覆盖 | 在 SQLite WAL 事务中执行条件更新 `WHERE ... AND lock_version = ?`，命中 0 行时抛出乐观锁冲突异常 | `src/patent_rag_vault/acl_pre_filter/service.py`, `src/patent_rag_vault/version_invalidator/service.py` | `tests/test_acl_pre_filter.py::TestAclPreFilter::test_optimistic_lock_rejects_stale_acl_update`, `tests/test_version_invalidator.py::TestVersionInvalidator::test_optimistic_lock_rejects_stale_revision_and_invalidation` |
| TRAP-43 | 权限裁剪后无可用文档/无命中检索及评测指标防 0/0 崩溃并返回显式状态码 | 空语料、空命中、零相关标签、空 ECE 分桶均做零分母保护，返回显式状态码与安全浮点指标 | `src/patent_rag_vault/acl_pre_filter/clearance_gate.py`, `src/patent_rag_vault/hybrid_locator/ranker.py`, `src/patent_rag_vault/rag_tribunal/docket.py` | `tests/test_acl_pre_filter.py::TestAclPreFilter::test_empty_after_acl_filter_and_revoked_examiner_safe_status`, `tests/test_hybrid_locator.py::TestHybridLocator::test_empty_results_and_zero_denominator_metrics_safe` |
| TRAP-44 | 未校准证据支撑度温度缩放降低 ECE，并对无证据/分布外提问触发显式拒答 | 基于验证集对数几率拟合标量温度 $T > 0$ 最小化 NLL 与 ECE；当校准置信度或技术词覆盖度低于阈值时显式拒答 | `src/patent_rag_vault/citation_grounder/calibrator.py`, `src/patent_rag_vault/citation_grounder/service.py` | `tests/test_citation_grounder.py::TestCitationGrounder::test_temperature_scaling_reduces_ece_and_nll_on_overconfident_logits`, `tests/test_citation_grounder.py::TestCitationGrounder::test_ood_or_low_coverage_question_triggers_explicit_refusal` |
| TRAP-45 | 含全角符号/化学上下标/中英混排专利条款分块后字符级 Offset 精确切片还原原文 | 禁止在索引切分前对原文做 NFKC 变形；索引折叠独立存于 `normalized_search_text`，对原文与引用切片逐项核验 `raw[s:e] == verbatim` | `src/patent_rag_vault/clause_chunker/parser.py`, `src/patent_rag_vault/citation_grounder/calibrator.py` | `tests/test_clause_chunker.py::TestClauseChunker::test_exact_codepoint_offsets_preserve_chemical_and_fullwidth_text`, `tests/test_clause_chunker.py::TestClauseChunker::test_anti_naive_nfkc_premature_normalization_causes_offset_drift` |
| TRAP-50 | BM25 词法分与向量余弦分异构尺度 RRF/分位数融合，放大一路倍数不改变排序 | 基于各路严格排名的 RRF 与经验分位数加权融合，纯序数运算确保单路线性倍增不改变排序与融合分 | `src/patent_rag_vault/hybrid_locator/ranker.py` | `tests/test_hybrid_locator.py::TestHybridLocator::test_scale_invariant_rrf_quantile_fusion_resists_heterogeneous_rescaling` |
| TRAP-53 | 单条多轮提问与批量拼批检索输出证据排序与分数逐项一致（Batch Invariance） | 指代改写、BM25/向量打分与全链路审理均为无跨请求状态耦合的纯单请求计算，并固定确定性平局打破键 | `src/patent_rag_vault/turn_rewriter/resolver.py`, `src/patent_rag_vault/hybrid_locator/service.py`, `src/patent_rag_vault/rag_tribunal/service.py` | `tests/test_turn_rewriter.py::TestTurnRewriter::test_single_vs_batch_rewrite_strict_batch_invariance`, `tests/test_hybrid_locator.py::TestHybridLocator::test_single_and_batch_retrieval_strict_batch_invariance` |
| TRAP-54 | 文档版本失效或 ACL 权限变更后自动拒绝陈旧检索缓存并重算 | SQLite WAL 维护全局 `acl_epoch` 与 `version_epoch`，变更即清理旧缓存；读取缓存时双重校验 epoch 与活跃版本集合，陈旧即记 `STALE_REJECTED` 并重算 | `src/patent_rag_vault/core/vault_db.py`, `src/patent_rag_vault/hybrid_locator/service.py`, `src/patent_rag_vault/version_invalidator/service.py` | `tests/test_hybrid_locator.py::TestHybridLocator::test_stale_cache_rejected_when_version_epoch_drifts_or_edition_invalidated`, `tests/test_rag_tribunal.py::TestRagTribunal::test_edition_invalidation_propagation_updates_epochs_and_refuses_removed_evidence` |
