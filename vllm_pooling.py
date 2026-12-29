"""Small models served by their own vLLM containers on the discrete card."""
import asyncio
import base64
from pathlib import Path

# kind: (folder under <weights>/vllm, port, share of the card vLLM must find free)
MODELS = {
    "vllm_embedding": ("bge-large-zh-v1.5", 39341, .05),
    "vllm_rerank": ("bge-reranker-large", 39342, .05),
    # not a pooling model: the recogniser of PaddleOCR-VL, which the official pipeline service calls
    "vllm_ocrvl": ("PaddleOCR-VL-1.8-0.9B", 39343, .25),
    # text and pictures: one model embeds both into one space, the other reranks both
    "vllm_vl_embedding": ("Qwen3-VL-Embedding-2B", 39344, .2),
    "vllm_vl_rerank": ("Qwen3-VL-Reranker-2B", 39345, .2),
}
KINDS = tuple(MODELS)
VL_EMBED, VL_RERANK = "vllm_vl_embedding", "vllm_vl_rerank"
VL = (VL_EMBED, VL_RERANK)
# the reranker's official prompt; vLLM takes the template itself on its command line
TEMPLATE = Path(__file__).with_name("qwen3_vl_reranker.jinja")
INSTRUCT = "Represent the user's input."


def present(root, kind):
    folder = Path(root)/"vllm"/MODELS[kind][0]
    return (folder/"config.json").is_file() and (folder/"tokenizer.json").is_file()


def url(kind, offset=0):
    path = dict(vllm_embedding="/v1/embeddings", vllm_rerank="/v1/rerank", vllm_ocrvl="/v1",
                vllm_vl_embedding="/v1/embeddings", vllm_vl_rerank="/v1/rerank")[kind]
    return f"http://127.0.0.1:{MODELS[kind][1]+offset}{path}"


class Client:
    """The same call shape as a native worker, over the vLLM HTTP API."""
    concurrent = True

    def __init__(self, client, kind):
        self.client, self.kind = client, kind

    async def post(self, body):
        return (await self.client.post(url(self.kind), json=body, timeout=120)).raise_for_status().json()

    async def infer(self, *args):
        """vllm_vl_*: an input is a text, or dict(image=<base64 JPEG>) for a picture."""
        model = MODELS[self.kind][0]
        if self.kind == VL_EMBED:  # one conversation per input
            gate = asyncio.Semaphore(8)

            async def one(item):
                messages = [dict(role="system", content=[dict(type="text", text=INSTRUCT)]),
                            dict(role="user", content=parts(item))]
                async with gate:
                    data = await self.post(dict(model=model, messages=messages, encoding_format="float",
                                                add_generation_prompt=True, add_special_tokens=True))
                return data["data"][0]["embedding"]
            return list(await asyncio.gather(*(one(item) for item in args[0])))
        if self.kind == VL_RERANK:
            side = lambda item: item if isinstance(item, str) else dict(content=parts(item))
            data = await self.post(dict(model=model, query=side(args[0]), documents=[side(d) for d in args[1]]))
            return [(row["index"], row["relevance_score"]) for row in data["results"]]
        if self.kind == "vllm_ocrvl":  # one picture of text in, the text out
            data = (await self.client.post(url(self.kind)+"/chat/completions", json=ocr_body(args[0]),
                                           timeout=120)).raise_for_status().json()
            return data["choices"][0]["message"]["content"]
        body = (dict(model=model, input=args[0]) if self.kind == "vllm_embedding"
                else dict(model=model, query=args[0], documents=args[1]))
        data = await self.post(body)
        if self.kind == "vllm_embedding":
            return [row["embedding"] for row in data["data"]]
        return [(row["index"], row["relevance_score"]) for row in data["results"]]


def ocr_body(png):
    """The chat request that has PaddleOCR-VL read one picture (base64 PNG)."""
    content = [dict(type="image_url", image_url=dict(url="data:image/png;base64,"+png)),
               dict(type="text", text="OCR:")]
    return dict(model=MODELS["vllm_ocrvl"][0], messages=[dict(role="user", content=content)],
                max_tokens=1024, temperature=0)


def parts(item):
    """The message content of a text or of a picture."""
    if isinstance(item, str):
        return [dict(type="text", text=item)]
    return [dict(type="image_url", image_url=dict(url="data:image/jpeg;base64,"+item["image"]))]
