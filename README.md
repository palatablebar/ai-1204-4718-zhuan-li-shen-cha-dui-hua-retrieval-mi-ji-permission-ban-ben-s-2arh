> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 专利审查对话检索与密级权限版本失效核验引擎 (`patent_rag_vault`)

面向专利实质审查场景的多轮对话检索（Conversational RAG）与密级权限-版本失效核验引擎。系统以纯 Python 3.11 标准库实现（零第三方依赖），内置 SQLite WAL 持久化存储，围绕“审查员多轮专利提问 -> 密级权限前置裁剪片段 -> 生效版本实时核验 -> 校准置信度与精确原文字符级 Offset 溯源答复”提供 CLI 与 HTTP API 服务。

## 核心架构（7 个物理独立业务模块）

- `src/patent_rag_vault/clause_chunker/`：专利权利要求书与说明书结构化分块，保留每个 Chunk 与句级跨度的精确字符级 Offset `[char_start, char_end)`，兼容全角符号、化学上下标与中英混排。
- `src/patent_rag_vault/turn_rewriter/`：审查员多轮对话指代消解与主题词改写，无状态执行，严格保障单条与批量改写结果一致（Batch Invariance）。
- `src/patent_rag_vault/acl_pre_filter/`：检索前强制执行密级、审查部组与 IPC 范围的行级权限（ACL）前置裁剪，采用乐观锁控制权限变更与撤回。
- `src/patent_rag_vault/hybrid_locator/`：BM25 权利要求词法检索与技术特征稀疏向量余弦相似度双路混合检索，采用尺度不变的 RRF + 经验分位数融合与空结果安全状态码，并在命中缓存前校验 SQLite `acl_epoch` / `version_epoch`。
- `src/patent_rag_vault/version_invalidator/`：专利公开版与实质审查修订版的半开生效时间窗 `[effective_from, effective_until)` 重叠检测、乐观锁修订提交、撤回/失效版本实时拦截及缓存自动作废。
- `src/patent_rag_vault/citation_grounder/`：证据支撑度温度缩放校准（降低 ECE 与 NLL）、逐句原文字符级 Offset 对齐核验以及无依据/分布外问题显式拒答。
- `src/patent_rag_vault/rag_tribunal/`：全链路审查对话编排、版本与权限拦截台账持久化及合规审计汇总。

## 快速运行（无需安装第三方依赖）

```bash
# 1. 运行全部单元测试与端到端集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. 运行基线多轮检索、校准与版本/权限传播演示
PYTHONPATH=src python3 -m patent_rag_vault.cli demo

# 3. 运行脏数据与降级场景（越权裁剪、撤回审查员、OOD 拒答、时间窗重叠冲突、陈旧乐观锁冲突）
PYTHONPATH=src python3 -m patent_rag_vault.cli degraded

# 4. 启动内置 HTTP API 服务
PYTHONPATH=src python3 -m patent_rag_vault.server --host 127.0.0.1 --port 8000
```

## CLI 子命令

- `demo`：使用样例语料执行多轮指代消解、温度缩放校准、Batch Invariance 校验、缓存命中、版本失效与 ACL 撤回传播演示。
- `degraded`：执行越权查询、停权审查员、分布外提问、未生效时间窗查询、时间窗重叠注册冲突与陈旧乐观锁冲突演示。
- `ask --examiner <ID> --query <TEXT>`：提交单轮或多轮审查问题并落库台账。
- `invalidate-edition --edition-id <ID> --expected-lock-version <V>`：乐观锁作废指定专利修订版并清空陈旧检索缓存。
- `revoke-acl --examiner-id <ID> --expected-lock-version <V>`：乐观锁撤回审查员权限并递增 `acl_epoch`。
- `audit`：输出台账合规统计与版本/权限墓碑记录。

## 容器部署

```bash
docker compose up --build
curl http://127.0.0.1:18218/healthz
curl http://127.0.0.1:18218/routes
```

更多契约与工程深度细节见 [docs/SPEC.md](docs/SPEC.md) 与 [docs/DEPTH.md](docs/DEPTH.md)。
