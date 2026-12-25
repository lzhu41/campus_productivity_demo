"""Small models served by their own vLLM containers on the discrete card."""
from pathlib import Path

# kind: (folder under <weights>/vllm, port, share of the card vLLM must find free)
MODELS = {
    "vllm_embedding": ("bge-large-zh-v1.5", 39341, .05),
    "vllm_rerank": ("bge-reranker-large", 39342, .05),
}
KINDS = tuple(MODELS)


def present(root, kind):
    folder = Path(root)/"vllm"/MODELS[kind][0]
    return (folder/"config.json").is_file() and (folder/"tokenizer.json").is_file()


def url(kind, offset=0):
    path = "/v1/embeddings" if kind == "vllm_embedding" else "/v1/rerank"
    return f"http://127.0.0.1:{MODELS[kind][1]+offset}{path}"


class Client:
    """The same call shape as a native worker, over the vLLM HTTP API."""
    concurrent = True

    def __init__(self, client, kind):
        self.client, self.kind = client, kind

    async def infer(self, *args):
        model = MODELS[self.kind][0]
        body = (dict(model=model, input=args[0]) if self.kind == "vllm_embedding"
                else dict(model=model, query=args[0], documents=args[1]))
        data = (await self.client.post(url(self.kind), json=body, timeout=120)).raise_for_status().json()
        if self.kind == "vllm_embedding":
            return [row["embedding"] for row in data["data"]]
        return [(row["index"], row["relevance_score"]) for row in data["results"]]
