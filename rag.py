"""阶段 1·在线问答 —— 朴素 RAG:检索 → 增强 → 生成(一条线)。

对应 RAG 四步里的后三步(笔记 Agent核心/07):
  Retrieval(检索):把问题向量化,去向量库找最相关的 top-k 块
  Augmentation(增强):把检索到的块和问题拼成一个「开卷」prompt
  Generation(生成):让 DeepSeek 基于这个上下文回答,没有就说不知道(防幻觉)

和阶段 3 的 Agentic RAG 的区别:这里是「无脑查一次」,不经过 ReAct 循环判断要不要查。

运行:python rag.py
"""
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows 中文 / emoji 不崩

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from embeddings import get_embedder

load_dotenv()

TOP_K = 5  # 检索召回的块数(笔记 07:召回太少可能漏,太多会稀释 + 烧 token)

# 生成模型:DeepSeek(和 llm-chatbot/agent.py 一致;DeepSeek 没有 embedding 接口,所以 embedding 另走 GLM/本地)
llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# 连到和 build_index 同一个 collection(名字含后端+维度,保证两边一致)
embedder = get_embedder()
coll_name = f"rag_{embedder.name}_{embedder.dim}"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))  # 脚本所在目录,定位 chroma_db 不受 cwd 影响
_chroma = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "chroma_db"))
try:
    collection = _chroma.get_collection(coll_name)
except Exception:
    raise SystemExit(
        f"⚠️ 找不到 collection「{coll_name}」。先跑一次 `python build_index.py` 建库。"
    )


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """检索:问题向量化 → 向量库里找 top-k 最近邻(笔记 07 Retrieval)。"""
    qvec = embedder.embed([query])[0]
    res = collection.query(query_embeddings=[qvec], n_results=top_k)
    docs = res["documents"][0]
    dists = res["distances"][0]
    metas = res["metadatas"][0]
    # Chroma 默认距离越小越相关
    return [
        {"text": d, "distance": dist, "source": m["source"]}
        for d, dist, m in zip(docs, dists, metas)
    ]


def build_prompt(query: str, retrieved: list[dict]) -> str:
    """增强:把检索块拼进 prompt(笔记 07 Augmentation)。"""
    context = "\n\n---\n\n".join(f"[来自 {r['source']}] {r['text']}" for r in retrieved)
    return (
        "你是一个严谨的助手,只能根据下面提供的 CONTEXT 回答 QUESTION。\n"
        "如果 CONTEXT 里没有相关信息,就直接说「根据现有资料无法回答」,不要编造。\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION:\n{query}"
    )


def generate(prompt: str) -> str:
    """生成:DeepSeek 基于增强 prompt 回答(笔记 07 Generation)。"""
    resp = llm.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,  # 偏低温度:基于检索资料作答,要稳定、少发散
    )
    return resp.choices[0].message.content


def rag_answer(query: str) -> str:
    """朴素 RAG 一条线:检索 → 增强 → 生成。"""
    print(f"\n🔍 检索 top-{TOP_K} …")
    retrieved = retrieve(query)
    for i, r in enumerate(retrieved, 1):
        preview = r["text"][:60].replace("\n", " ")
        print(f"   [{i}] (距离 {r['distance']:.3f}, 来自 {r['source']}) {preview}…")

    prompt = build_prompt(query, retrieved)
    answer = generate(prompt)
    print(f"\n💡 回答:\n{answer}")
    return answer


if __name__ == "__main__":
    print("朴素 RAG 已启动!输入问题问答,输入 quit 退出。")
    print("试试问(注意看检索召回的内容):\n  · temperature 调高会怎样\n  · RAG 解决什么问题\n  · ReAct 是什么\n")
    while True:
        q = input("\n你: ").strip()
        if q.lower() == "quit":
            break
        if not q:
            continue
        rag_answer(q)
