"""阶段 2 · chunking 对比 —— 同一个问题,用不同 chunk_size 建库检索,直观看切大/切小的差异。

对应笔记 Agent核心/08 的 Q1 / Q2:
  · 切太大 → 一块混进多个话题,向量是「混合质心」,被稀释、区分度下降 → 召回噪声
  · 切太小 → 上下文断裂(代词、因果链),且块太碎语义单薄

用 EphemeralClient(内存库),跑完即弃,不写盘、不污染 chroma_db/。

用法:python compare_chunking.py
"""
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows 中文 / emoji 不崩

import chromadb
from dotenv import load_dotenv

from build_index import DOCS_DIR, chunk_text, load_docs
from embeddings import get_embedder

load_dotenv()

# 要对比的 chunk_size(字符数):小 / 中 / 大
CHUNK_SIZES = [64, 300, 1024]
OVERLAP = 30   # 对比时统一用小重叠,突出 chunk_size 本身的影响
TOP_K = 2      # 每个问题只看最相关的前 2 块,便于横向对比

# 测试问题(覆盖不同文档,有明确的「正确出处」)
TEST_QUESTIONS = [
    "temperature 调高会怎样",   # 正确出处:01-llm-基础.txt
    "RAG 解决什么问题",         # 正确出处:03-rag-概念.txt
]


def main():
    embedder = get_embedder()
    docs = load_docs(DOCS_DIR)
    if not docs:
        print("⚠️ docs/ 没有 .txt,先建知识库。")
        return

    for cs in CHUNK_SIZES:
        print("\n" + "=" * 60)
        print(f"chunk_size = {cs} 字符")
        print("=" * 60)

        # ① 所有文档按这个 chunk_size 切块
        chunks = []
        for _fname, text in docs:
            chunks.extend(chunk_text(text, cs, OVERLAP))
        print(f"📄 {len(docs)} 篇文档 → 切成 {len(chunks)} 块(块越小 → 块越多)")

        # ② 嵌入 + 建内存临时库(EphemeralClient,跑完即弃)
        vecs = embedder.embed(chunks)
        client = chromadb.EphemeralClient()
        coll = client.create_collection(name=f"cmp_{cs}")
        coll.add(documents=chunks, embeddings=vecs, ids=[str(i) for i in range(len(chunks))])

        # ③ 对每个测试问题检索,打印 top-k
        for q in TEST_QUESTIONS:
            qvec = embedder.embed([q])[0]
            res = coll.query(query_embeddings=[qvec], n_results=TOP_K)
            print(f"\n  Q: {q}")
            for doc, dist in zip(res["documents"][0], res["distances"][0]):
                preview = doc[:55].replace("\n", " ")
                print(f"    (距离 {dist:.3f}) {preview}…")

    print("\n" + "=" * 60)
    print("💡 观察要点(对应 08 笔记):")
    print("  · chunk_size=64(小):块多、每块短,距离往往更近(精准定位),但内容可能被切断、信息不全")
    print("  · chunk_size=1024(大):块少、每块长,距离往往偏大(质心稀释),但上下文更完整")
    print("  · 这正是「检索要小而准 / 生成要大而全」矛盾的活样本——也是 chunk expansion 的动机")


if __name__ == "__main__":
    main()
