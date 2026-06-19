"""阶段 3 · Agentic RAG —— 把「检索知识库」做成一个工具,套进 ReAct 循环。

对应笔记 Agent核心/07 的「Agentic RAG = 检索当工具的 ReAct」:
  · 朴素 RAG(rag.py)是「无脑查一次」:不管问啥,都检索一次 → 拼 prompt → 答
  · Agentic RAG 让 agent 自己判断:
      - 要不要查?(常识问题可能不用查)
      - 查什么?(自己构造检索词)
      - 查几次?(一次不够换个词再查)
      - 够了吗?(信息够了就答,不够继续查)
  · 本质:把 knowledge_search 当成一个 tool,塞进 agent.py 的 while tool_calls 循环

复用 llm-chatbot/agent.py 的 ReAct 骨架(while 循环 + max_iter 兜底 + Windows 编码修复),
只把「工具」从 get_weather / calculate 换成 knowledge_search(检索本项目的 Chroma 向量库)。

运行:python rag_agent.py
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")  # Windows 中文 / emoji 不崩

import chromadb
from dotenv import load_dotenv
from openai import OpenAI

from embeddings import get_embedder

load_dotenv()

# 生成模型:DeepSeek(和 agent.py / rag.py 一致)
llm = OpenAI(api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com")

# 连到 build_index 建好的向量库(和 rag.py 用同一个 collection)
embedder = get_embedder()
coll_name = f"rag_{embedder.name}_{embedder.dim}"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
_chroma = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "chroma_db"))
try:
    collection = _chroma.get_collection(coll_name)
except Exception:
    raise SystemExit(
        f"⚠️ 找不到 collection「{coll_name}」。先跑 `python build_index.py` 建库。"
    )

TOP_K = 3  # 每次检索召回的块数


# ===== 工具:检索私有知识库(这就是 Agentic RAG 的「Act」) =====
def knowledge_search(query: str) -> str:
    """检索本地知识库,返回最相关的几块文本(供 agent 当 Observation 用)。"""
    qvec = embedder.embed([query])[0]
    res = collection.query(query_embeddings=[qvec], n_results=TOP_K)
    docs = res["documents"][0]
    if not docs:
        return "知识库里没找到相关内容。"
    return "\n---\n".join(docs)  # 几块拼成一段,作为 Observation 喂回 agent


# ===== 工具说明书(给 LLM 看,让它知道有这个工具、何时用) =====
tools = [
    {
        "type": "function",
        "function": {
            "name": "knowledge_search",
            "description": (
                "检索私有知识库(内容是 LLM / Transformer / RAG / ReAct 等学习笔记)。"
                "当用户问到这些主题、或需要相关事实时调用;一次查一个关键词或问题,"
                "信息不够可以换个词再查。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索关键词或问题,如 'temperature 的作用'"}
                },
                "required": ["query"],
            },
        },
    }
]

available_functions = {"knowledge_search": knowledge_search}


def rag_agent(user_input: str, max_iter: int = 5) -> str:
    """Agentic RAG:agent 自主决定查不查、查几次、够了就答。

    循环(每一轮,和 agent.py 的 ReAct 一样):
      问 LLM(带 tools) → 看 msg.tool_calls
        ├ 没有 tool_calls → 信息够了,直接作答(★ 自主终止)
        └ 有 tool_calls  → 执行 knowledge_search → 结果以 tool 角色回灌 → 下一轮
    """
    messages = [
        {
            "role": "system",
            "content": (
                "你是一个会逐步思考、按需检索知识库的助手。"
                "可调工具:knowledge_search(查学习笔记知识库,主题含 LLM/Transformer/RAG/ReAct)。"
                "用户提问时,按需用 knowledge_search 检索,基于检索结果回答;"
                "检索不到就说不知道,不要编造。复杂问题可以多次检索不同关键词。"
            ),
        },
        {"role": "user", "content": user_input},
    ]

    for i in range(max_iter):  # ⚙️ 兜底:最多循环 max_iter 轮
        resp = llm.chat.completions.create(model="deepseek-chat", messages=messages, tools=tools)
        msg = resp.choices[0].message

        # ★ 终止:这一轮不调工具 → agent 认为信息够了,直接作答
        if not msg.tool_calls:
            print(f"\n💡 最终答案: {msg.content}")
            return msg.content

        # 调工具:执行 knowledge_search,结果以 tool 角色回灌
        print(f"\n─── 第 {i + 1} 轮 ───")
        messages.append(msg)  # ⚠️ 必须带 tool_calls 字段,否则下一轮 LLM 不知道自己调过啥
        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            result = available_functions[name](**args)  # 真正执行检索
            print(f"  Thought→Action: {name}({args})")
            print(f"  Observation: {result[:80]}…")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    print("\n⚠️ 达到最大迭代,强制停止(agent 一直在查但没收敛)。")
    return ""


if __name__ == "__main__":
    print("Agentic RAG 已启动!输入问题,输入 quit 退出。")
    print("试试问(看 agent 怎么自主检索、要不要多查):\n  · temperature 和 top-p 有什么区别\n  · RAG 和 ReAct 各解决什么问题,有什么联系\n")
    while True:
        q = input("\n你: ").strip()
        if q.lower() == "quit":
            break
        if not q:
            continue
        rag_agent(q)
