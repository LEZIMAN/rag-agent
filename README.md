# rag-agent —— RAG 检索增强生成(教学型)

把 RAG(检索增强生成)理论真正跑起来:**离线**把文档切块、嵌入、存进向量库;**在线**把用户问题检索最相关的片段、拼进 prompt,让大模型「开卷答题」。

> 配套笔记(理论):[RAG 检索增强生成精读](../../笔记/Agent核心/07-RAG检索增强生成精读.md) · [Embedding 与切块策略精读](../../笔记/Agent核心/08-Embedding与切块策略精读.md)

## 架构

```mermaid
flowchart LR
  subgraph 离线["离线 · 摄入 Ingestion(build_index.py)"]
    D["docs/*.txt"] --> CH["切块 chunking"]
    CH --> EM["嵌入 embedding"]
    EM --> DB[("Chroma 向量库")]
  end
  subgraph 在线["在线 · 检索增强生成(rag.py)"]
    Q["用户问题"] --> EMQ["嵌入"]
    EMQ --> RET["检索 top-k"]
    DB --> RET
    RET --> AUG["拼进 prompt"]
    AUG --> LLM["DeepSeek 生成"]
  end
```

## 技术栈

| 环节 | 选型 |
|---|---|
| 生成(LLM) | DeepSeek `deepseek-chat`(OpenAI SDK 兼容) |
| Embedding | **双后端可切换**:本地 `sentence-transformers` `bge-small-zh-v1.5`(默认)/ GLM `embedding-3` |
| 向量库 | Chroma(本地持久化,`chroma_db/`) |

> **为什么 embedding 和生成用不同的服务?** DeepSeek 没有 embedding 接口,所以 embedding 单独走本地模型或 GLM。生成和嵌入用两个独立 client。embedding 后端用 `.env` 的 `EMBEDDING_BACKEND` 切换,见 `embeddings.py`。

## 快速开始

```bash
# 1. 建虚拟环境
python -m venv venv
venv/Scripts/activate          # Windows;Mac/Linux 用 source venv/bin/activate

# 2. 装依赖(默认 local 后端,会装 torch)
pip install -r requirements.txt

# 3. 配 .env(拷贝模板,填 key)
cp .env.example .env           # 至少填 DEEPSEEK_API_KEY;local 后端不需要 ZHIPU_API_KEY

# 4. 建向量库(离线:读 docs/ → 切块 → 嵌入 → 入库)
python build_index.py

# 5. 问答(在线:检索 → 增强 → 生成)
python rag.py
```

## 项目结构

```
rag-agent/
├── docs/              # 知识库(检索源,纯文本)
├── embeddings.py      # ★ embedding 后端统一封装(GLMEmbedder / LocalEmbedder + get_embedder)
├── build_index.py     # 离线建库(切块-嵌入-入库,支持 --chunk-size 参数)
├── rag.py             # 朴素 RAG 问答(检索-增强-生成)
├── compare_chunking.py # (阶段2)对比不同 chunk_size 的检索效果
├── rag_agent.py       # (阶段3)Agentic RAG:检索当 tool 套 ReAct 循环
├── chroma_db/         # 向量库持久化(.gitignore,可随时用 build_index.py 重建)
├── .env.example       # 配置模板
└── requirements.txt
```

## 三阶段(教学递进)

| 阶段 | 状态 | 内容 | 对应笔记 |
|---|---|---|---|
| **1 朴素 RAG** | ✅ 完成 | 建库 + 一条线问答(检索→增强→生成) | 07 四步、08 切块/embedding |
| **2 chunking 对比** | ✅ 完成 | `build_index --chunk-size` 参数化;`compare_chunking.py` 自动对比 64/300/1024 的检索差异 | 08 Q1/Q2、谱系 |
| **3 Agentic RAG** | ✅ 完成 | 检索做成 tool,套 ReAct 循环,agent 自主决定查不查/查几次(支持多跳并行检索) | 07 Agentic RAG |

## 踩坑记录

- **GLM Coding Plan 套餐不含 embedding-3**:用智谱 key 调 `embedding-3` 会报 `1113`(资源/余额不足,429)。该套餐只覆盖 GLM chat。→ 本项目默认用 `local` 后端;若改用 GLM embedding,需确保账户开通了 embedding 权限/额度。
- **Windows 中文/emoji 输出**:默认 GBK 终端 print emoji 会崩,脚本里 `sys.stdout.reconfigure(encoding="utf-8")`。
- **国内下 HuggingFace 模型慢**:`embeddings.py` 设 `HF_ENDPOINT=https://hf-mirror.com` 走镜像。
- **维度不兼容**:换 embedding 后端 = 维度变(GLM 2048 / local 512),必须换 collection。代码用 `rag_{后端}_{维度}` 命名规避。

## 试一试(建库后)

```
· temperature 调高会怎样        ← 库里有,会 grounded 回答
· RAG 解决什么问题              ← 库里有
· ReAct 是什么                  ← 库里有
· 2024 诺贝尔和平奖得主是谁      ← 库里没有,会回「无法回答」(防幻觉)
```
