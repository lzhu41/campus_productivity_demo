"""Stand-alone models on the service page. They can be started, warmed and measured,
but are not stages of the meeting chain. Served by ir_worker.py as resident IR processes.
"""
import base64
import io
import wave
from pathlib import Path

from ingest import InputError


# kind: (catalog folder, model name, precision, IR graphs relative to the folder)
MODELS = {
    "siglip": ("siglip2", "SigLIP2-base-patch16-224", "FP16", ("vision", "text")),
    "siglip_int8": ("siglip2_int8", "SigLIP2-base-patch16-224", "INT8", ("vision", "text")),
    "whisper": ("whisper_int8", "whisper-large-v3-turbo", "INT8", ()),  # OpenVINO GenAI layout
    "vl_embedding": ("qwen3vl_embedding", "Qwen3-VL-Embedding-2B", "INT8", ("text",)),
    "vl_rerank": ("qwen3vl_reranker", "Qwen3-VL-Reranker-2B", "INT8", ("text",)),
}
KINDS = tuple(MODELS)+("vllm_embedding", "vllm_rerank")
GENAI = ("whisper",)  # run through a GenAI pipeline; the others call the Runtime directly
UNITS = dict(vllm_embedding="queries", vllm_rerank="pairs", siglip="pairs", siglip_int8="pairs", whisper="clips", vl_embedding="queries", vl_rerank="pairs")
SPECS = dict(vllm_embedding="1 text", vllm_rerank="4 pairs", siglip="1 image 224×224 + 1 text", siglip_int8="1 image 224×224 + 1 text",
             whisper="2 s synthetic audio", vl_embedding="1 text · 256 tokens",
             vl_rerank="4 pairs · 256 tokens")
WHISPER_FILES = tuple(f"openvino_{part}.{suffix}" for part in ("encoder_model", "decoder_model", "tokenizer",
                                                                "detokenizer") for suffix in ("xml", "bin"))

LENGTH, END = 256, 151643
SYSTEM = ("Judge whether the Document meets the requirements based on the Query and the Instruct "
          "provided. Note that the answer can only be \"yes\" or \"no\".")
INSTRUCT = "Given a search query, retrieve relevant candidates that answer the query."
QUERY = "项目评审会需要准备什么？"
DOCS = ["评审会需要进度表和风险清单。", "办公用品登记单。", "周五下午组织团建活动。", "打印机在三楼东侧。"]


def chat(system, user):
    return (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n")


def fit(ids, tail):
    """Shorten the content but keep the trailing template, then pad to the static length."""
    import numpy as np
    if len(ids) > LENGTH:
        ids = ids[:LENGTH-tail] + ids[-tail:]
    tokens = np.full((1, LENGTH), END, dtype=np.int64)
    tokens[0, :len(ids)] = ids
    return {"input_ids": tokens, "last_idx": np.array([len(ids)-1], dtype=np.int64)}


def discover(root):
    """(kind, folder) for every model whose files are all present and are not links."""
    for kind, (name, _, _, graphs) in MODELS.items():
        folder = root / name
        files = [folder/"tokenizer.json"]
        files += [folder/graph/"1"/f for graph in graphs for f in ("model.xml", "model.bin")]
        if kind == "whisper":
            files += [folder/f for f in (*WHISPER_FILES, "config.json", "generation_config.json")]
        if folder.resolve() == folder and all(p.is_file() and not p.is_symlink() for p in files):
            yield kind, folder


def size(folder, kind):
    if kind == "whisper":
        return sum((folder/f"openvino_{part}_model.bin").stat().st_size for part in ("encoder", "decoder")) / 1e9
    return sum((folder/graph/"1"/"model.bin").stat().st_size for graph in MODELS[kind][3]) / 1e9


def load(folder, target, kind):
    import numpy as np
    import openvino as ov
    from tokenizers import Tokenizer

    folder, core = Path(folder), ov.Core()
    if kind == "whisper":
        import openvino_genai as genai
        pipeline = genai.WhisperPipeline(str(folder), target)

        def transcribe(data):
            with wave.open(io.BytesIO(base64.b64decode(data))) as clip:
                if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16")
                audio = np.frombuffer(clip.readframes(clip.getnframes()), np.int16) / 32768
            return str(pipeline.generate(audio.astype("float32").tolist(), max_new_tokens=64))
        return transcribe
    models = {g: core.compile_model(str(folder/g/"1"/"model.xml"), target) for g in MODELS[kind][3]}
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))

    def unit(vector):
        return (vector / np.linalg.norm(vector)).astype("float32").tolist()

    if kind == "vl_embedding":
        def embed(texts):
            rows = []
            for text in texts:
                prompt = chat("Represent the user's input.", text)
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids + [END]
                rows.append(unit(models["text"](fit(ids, 6))[0][0]))
            return rows
        return embed

    if kind == "vl_rerank":
        def rank(query, docs):
            scores = []
            for i, doc in enumerate(docs):
                prompt = chat(SYSTEM, f"<Instruct>: {INSTRUCT}<Query>:{query}\n<Document>:{doc}")
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                logit = float(models["text"](fit(ids, 5))[0].ravel()[0])
                scores.append((i, float(1 / (1 + np.exp(-logit)))))
            return sorted(scores, key=lambda item: -item[1])
        return rank

    import cv2

    def siglip(texts, images):
        result = {"text": [], "image": []}
        for text in texts:
            ids = tokenizer.encode(text.lower()).ids[:64]
            tokens = np.zeros((1, 64), dtype=np.int64)
            tokens[0, :len(ids)] = ids
            result["text"].append(unit(models["text"]([tokens])[0][0]))
        for data in images:
            image = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Unreadable image")
            image = cv2.cvtColor(cv2.resize(image, (224, 224), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2RGB)
            tensor = (image.astype("float32") / 127.5 - 1).transpose(2, 0, 1)[None]
            result["image"].append(unit(models["vision"]([tensor])[0][0]))
        return result
    return siglip


def valid(kind, args):
    """Shape of the JSON list a client may post."""
    def texts(value, limit):
        return (isinstance(value, list) and len(value) <= limit
                and all(isinstance(t, str) and len(t) <= 4000 for t in value))

    if not isinstance(args, list):
        return False
    if kind == "whisper":
        return len(args) == 1 and isinstance(args[0], str)
    if kind == "vl_embedding":
        return len(args) == 1 and texts(args[0], 32)
    if kind == "vl_rerank":
        return len(args) == 2 and isinstance(args[0], str) and texts(args[1], 32)
    return (len(args) == 2 and texts(args[0], 32) and isinstance(args[1], list) and len(args[1]) <= 8
            and all(isinstance(i, str) for i in args[1]))


def picture():
    """A synthetic picture; no user data is used for tests."""
    import cv2
    import numpy as np
    image = np.full((224, 224, 3), 240, dtype="uint8")
    cv2.rectangle(image, (30, 40), (190, 180), (60, 90, 200), -1)
    cv2.circle(image, (112, 110), 40, (40, 180, 60), -1)
    return base64.b64encode(cv2.imencode(".png", image)[1].tobytes()).decode()


def tone():
    """Two seconds of a synthetic tone as a base64 WAV."""
    import numpy as np
    wav = io.BytesIO()
    with wave.open(wav, "wb") as clip:
        clip.setparams((1, 2, 16000, 0, "NONE", "NONE"))
        clip.writeframes((3000*np.sin(np.arange(32000)*2*np.pi*440/16000)).astype(np.int16).tobytes())
    return base64.b64encode(wav.getvalue()).decode()


def sample(kind):
    """Arguments and a check of the reply for one synthetic request."""
    if kind == "whisper":
        return (tone(),), lambda r: isinstance(r, str)
    if kind == "vllm_embedding":
        return ([QUERY],), lambda r: len(r) == 1 and len(r[0]) == 1024
    if kind == "vllm_rerank":
        return (QUERY, DOCS), lambda r: sorted(i for i, _ in r) == list(range(len(DOCS)))
    if kind == "vl_embedding":
        return ([QUERY],), lambda r: len(r) == 1 and len(r[0]) == 2048
    if kind == "vl_rerank":
        return (QUERY, DOCS), lambda r: sorted(i for i, _ in r) == list(range(len(DOCS)))
    return ((["a blue square with a green circle"], [picture()]),
            lambda r: len(r["text"]) == len(r["image"]) == 1 and len(r["image"][0]) == 768)


async def invoke(api, kind):
    args, check = sample(kind)
    if not check(await api.native[kind].infer(*args)):
        raise InputError("模型输出异常 / Unexpected output")
    return len(DOCS) if kind in ("vl_rerank", "vllm_rerank") else 1
