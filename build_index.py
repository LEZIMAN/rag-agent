"""阶段 1·离线建库 —— 把 docs/ 里的文档变成「可被检索的向量库」。

对应 RAG 四步里的「摄入 Ingestion」(笔记 Agent核心/07),以及切块策略(笔记 08):
  读文档 → 切块(chunking)→ 嵌入(embedding)→ 存进向量库(Chroma)

为什么必须切块?两个原因(笔记 08 Part 3):
  ① embedding 模型有上下文窗口,超了会被截断、丢信息;
  ② 一整篇一个向量太「糊」(多话题混合质心),检索时定位不到具体段落。
切块的核心矛盾:块太大 → 召回噪声(质心稀释);块太小 → 丢上下文(指代断裂)。
这里先用最简单的「固定大小 + 重叠」切(笔记 08 谱系①),阶段 2 再对比不同大小。

运行:python build_index.py
"""
import glob
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows 中文 / emoji 不崩

import chromadb
from dotenv import load_dotenv

from embeddings import get_embedder

load_dotenv()

# ===== 切块参数(笔记 08 Part 3/4)=====
CHUNK_SIZE = 300  # 每块字符数。教学起步用 300;阶段 2 会对比 64 / 300 / 1024
OVERLAP = 50      # 相邻块重叠字符数,缓解「从句子中间切断」(治标,治不了指代断裂)
# 用脚本所在目录定位 docs/ 和 chroma_db/,从任何工作目录运行都能找到(不受 cwd 影响)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """固定大小切块 + 重叠(笔记 08 谱系①,最简单的起步策略)。

    step = chunk_size - overlap:每前进这么多字符切一块,相邻块共享 overlap 个字符。
    重叠防止把一个完整句子从中间剪断,但治不了「代词指代」这类跨块依赖(见 08 Q2)。
    """
    step = chunk_size - overlap
    if step <= 0:
        raise ValueError("overlap 必须小于 chunk_size,否则会死循环")
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += step
    return chunks


def load_docs(docs_dir: str) -> list[tuple[str, str]]:
    """读 docs/ 下所有 .txt,返回 [(文件名, 全文), ...]。"""
    pairs = []
    for path in sorted(glob.glob(os.path.join(docs_dir, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            pairs.append((os.path.basename(path), f.read().strip()))
    return pairs


def main():
    # 命令行参数:调 chunk_size / overlap 做对比(阶段2)
    import argparse
    parser = argparse.ArgumentParser(description="离线建库:把 docs/ 切块嵌入存入 Chroma")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE, help=f"每块字符数(默认 {CHUNK_SIZE})")
    parser.add_argument("--overlap", type=int, default=OVERLAP, help=f"重叠字符数(默认 {OVERLAP})")
    args = parser.parse_args()
    print(f"📐 切块参数: chunk_size={args.chunk_size}, overlap={args.overlap}")

    embedder = get_embedder()  # 按 .env 选 glm / local

    # ① 读文档
    docs = load_docs(DOCS_DIR)
    if not docs:
        print(f"⚠️ {DOCS_DIR}/ 下没有 .txt 文件,先放点知识库进去。")
        return

    # ② 切块
    all_chunks, all_ids, all_metas = [], [], []
    for fname, text in docs:
        for ci, chunk in enumerate(chunk_text(text, args.chunk_size, args.overlap)):
            all_chunks.append(chunk)
            all_ids.append(f"{fname}__{ci}")  # 唯一 id(文件名 + 块序号)
            all_metas.append({"source": fname, "chunk": ci})  # 来源元信息,检索时能追溯到原文

    print(f"📄 文档 {len(docs)} 篇 → 切成 {len(all_chunks)} 块")
    lengths = [len(c) for c in all_chunks]
    print(f"   块长度: min={min(lengths)} / avg={sum(lengths)//len(lengths)} / max={max(lengths)} 字符")

    # ③ 嵌入:把每块文本变成向量(笔记 08 Part 1/2:语义→向量→距离=相关)
    print(f"🔢 用 {embedder.name} 后端嵌入 {len(all_chunks)} 块(维度 {embedder.dim})…")
    vectors = embedder.embed(all_chunks)

    # ④ 入库:Chroma 持久化
    # collection 名带 后端+维度:换 embedding 后端 = 维度变 = 必须用新 collection(笔记 08 关键坑)
    coll_name = f"rag_{embedder.name}_{embedder.dim}"
    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        client.delete_collection(coll_name)  # 幂等:重复运行就重建,避免 id 冲突
    except Exception:
        pass
    collection = client.get_or_create_collection(name=coll_name)
    collection.add(documents=all_chunks, embeddings=vectors, ids=all_ids, metadatas=all_metas)
    print(f"✅ 入库完成 → collection「{coll_name}」({collection.count()} 条)")
    print(f"   向量库存于 ./{DB_DIR}/(已被 .gitignore 忽略,不进 Git)")


if __name__ == "__main__":
    main()
