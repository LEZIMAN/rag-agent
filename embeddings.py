"""embedding 后端统一封装 —— 把「文本」变成「向量」(RAG 的数据地基)。

对应笔记 Agent核心/08《Embedding 与切块策略》Part 1/2:
  · embedding = 用一个模型把文本压成一根浮点数向量
  · 语义相近的文本,向量在空间里也相近 → 「向量距离」就度量了「相关度」
  · 检索的本质:把查询向量化,去库里找「向量距离最近」的块

本项目支持两个后端(用环境变量 EMBEDDING_BACKEND 切换):
  · glm   :智谱 GLM embedding-3(API 调用,2048 维,默认)—— 不用下模型、国内网络好
  · local :sentence-transformers 的 bge-small-zh(本地模型,512 维)—— 离线、免费

⚠️ 关键坑:两个后端维度不同(2048 vs 512)。Chroma 的 collection 维度一旦创建就固定,
   所以「换 embedding 后端 = 必须换 collection」(build_index.py 用 rag_{后端}_{维度} 命名规避)。
"""
import os
import sys

# Windows 中文终端默认 GBK,print 含 emoji(⚙️)会崩;和 llm-chatbot/agent.py 一样强制 utf-8
sys.stdout.reconfigure(encoding="utf-8")

# 本地后端走 HuggingFace 国内镜像,否则国内下不动模型
# setdefault 只在没设过时填,不覆盖用户自己的配置
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


class Embedder:
    """所有 embedding 后端的统一接口。

    不管底层是 API 还是本地模型,对外都只暴露三个东西:
      · embed(texts) :把一批文本变成一批向量
      · dim          :向量维度(用于 collection 命名 / 校验)
      · name         :后端名("glm"/"local",用于 collection 命名)
    """

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError

    @property
    def dim(self) -> int:
        raise NotImplementedError

    @property
    def name(self) -> str:
        raise NotImplementedError


class GLMEmbedder(Embedder):
    """智谱 GLM embedding-3 后端 —— 调 API 拿向量。

    特点:不用在本地存模型权重、维度高(2048,可调)、国内网络原生可达。
    代价:要联网、要 ZHIPU_API_KEY、按 token 计费(教学小数据几乎免费)。
    """

    def __init__(self, dimensions: int = 2048):
        from openai import OpenAI  # 必装依赖;延迟 import 让报错更贴近使用点

        key = os.getenv("ZHIPU_API_KEY")
        if not key:
            raise RuntimeError(
                "用 GLM 后端需要 ZHIPU_API_KEY。去 https://open.bigmodel.cn 注册,"
                "新用户有免费额度;把 key 填进 .env 的 ZHIPU_API_KEY。"
            )
        # 智谱 API 兼容 OpenAI 格式,换 base_url 就能复用同一个 SDK
        self._client = OpenAI(api_key=key, base_url="https://open.bigmodel.cn/api/paas/v4/")
        self._dimensions = dimensions
        self._model = "embedding-3"

    def embed(self, texts: list[str]) -> list[list[float]]:
        # API 对单次输入的条数 / 总长度有上限,大数据要分批。这里按 64 条一批。
        vecs: list[list[float]] = []
        batch = 64
        for i in range(0, len(texts), batch):
            resp = self._client.embeddings.create(
                model=self._model,
                input=texts[i : i + batch],
                dimensions=self._dimensions,
            )
            # resp.data 每项有 .embedding;按 index 排序,保证顺序和输入一致
            for d in sorted(resp.data, key=lambda x: x.index):
                vecs.append(d.embedding)
        return vecs

    @property
    def dim(self) -> int:
        return self._dimensions

    @property
    def name(self) -> str:
        return "glm"


class LocalEmbedder(Embedder):
    """本地 sentence-transformers 后端 —— 模型权重在本地算向量。

    特点:离线可用、完全免费、向量化过程全在本地可见。
    代价:首次要下模型(~100MB)+ 装 torch(几百 MB);维度 512。
    """

    def __init__(self):
        try:
            # 延迟 import:只用 GLM 后端的人就不必装 sentence-transformers / torch
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise RuntimeError(
                "用 local 后端需要 sentence-transformers。装一下:\n"
                "  pip install sentence-transformers\n"
                "(会拉 torch,体积较大;只用 GLM 的话,把 .env 的 EMBEDDING_BACKEND 设成 glm)"
            )
        # bge-small-zh-v1.5:智源出品,中文友好,512 维,CPU 能跑
        # 第一次会从 HF 镜像下载,之后缓存在本地
        self._model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    def embed(self, texts: list[str]) -> list[list[float]]:
        # sentence-transformers 一次能 encode 多条,直接返回 numpy 数组
        return self._model.encode(texts, convert_to_numpy=True).tolist()

    @property
    def dim(self) -> int:
        return 512  # bge-small-zh-v1.5 固定 512 维

    @property
    def name(self) -> str:
        return "local"


def get_embedder() -> Embedder:
    """按 .env 的 EMBEDDING_BACKEND 返回对应后端(默认 glm)。"""
    backend = os.getenv("EMBEDDING_BACKEND", "glm").lower().strip()
    print(f"⚙️ embedding 后端: {backend}")
    if backend == "glm":
        return GLMEmbedder()
    elif backend == "local":
        return LocalEmbedder()
    raise ValueError(
        f"不认识的 EMBEDDING_BACKEND='{backend}',只能是 'glm' 或 'local'。"
    )
