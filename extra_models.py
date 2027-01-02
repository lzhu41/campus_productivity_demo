"""Stand-alone models on the service page. They can be started, warmed and measured,
but are not stages of the meeting chain. Served by ir_worker.py as resident IR processes.
"""
import base64
import io
import wave
from pathlib import Path

from ingest import InputError
import npu
import qwen_vl
import testdata


# kind: (catalog folder, model name, precision, IR graphs relative to the folder)
MODELS = {
    "siglip": ("siglip2", "SigLIP2-base-patch16-224", "FP16", ("vision", "text")),
    "siglip_int8": ("siglip2_int8", "SigLIP2-base-patch16-224", "INT8", ("vision", "text")),
    "whisper": ("whisper_int8", "whisper-large-v3-turbo", "INT8", ()),  # OpenVINO GenAI layout
    "vl_embedding": ("qwen3vl_embedding", "Qwen3-VL-Embedding-2B", "INT8", ("text",)),
    "vl_rerank": ("qwen3vl_reranker", "Qwen3-VL-Reranker-2B", "INT8", ("text",)),
}
# the models of the official PaddleOCR pipeline, and the input a single-model test gives each
STD = {"std_doc_ori": (1, 3, 224, 224), "std_unwarp": (1, 3, 960, 736), "std_det": (1, 3, 960, 736),
       "std_line_ori": (1, 3, 80, 160), "std_rec": (1, 3, 48, 320)}
# a whole OCR pipeline as one service: PaddleOCR's own, and this demo's
# and the two deployments of PaddleOCR-VL (paddle_vl.py)
PIPES = ("ocr_std", "ocr_own", "ocr_vl", "ocr_vlov")
# PaddleOCR-VL's recogniser through OpenVINO; like vllm_ocrvl it reads one picture
KINDS = tuple(MODELS)+("vllm_embedding", "vllm_rerank", "vllm_ocrvl", "vllm_vl_embedding", "vllm_vl_rerank",
                       "ocrvl_ov")+tuple(STD)+PIPES
VL_KINDS = ("vl_embedding", "vl_rerank", "vllm_vl_embedding", "vllm_vl_rerank")
GENAI = ("whisper",)  # run through a GenAI pipeline; the others call the Runtime directly
UNITS = dict(vllm_embedding="queries", vllm_rerank="pairs", vllm_vl_embedding="queries", vllm_vl_rerank="pairs", siglip="pairs", siglip_int8="pairs", whisper="clips", vl_embedding="queries", vl_rerank="pairs",
             std_doc_ori="pages", std_unwarp="pages", std_det="pages", std_line_ori="lines", std_rec="lines",
             ocr_std="pages", ocr_own="pages", vllm_ocrvl="images", ocrvl_ov="images", ocr_vl="pages", ocr_vlov="pages")
SPECS = dict(vllm_embedding="1 text", vllm_rerank="4 pairs", vllm_vl_embedding="1 text + 1 image", vllm_vl_rerank="4 pairs + 1 image", siglip="1 image 224×224 + 1 text", siglip_int8="1 image 224×224 + 1 text",
             whisper="2 s synthetic audio", vl_embedding="1 text · 256 tokens + 1 image 640×480",
             vl_rerank="4 pairs · 256 tokens + 1 image 640×480",
             **{kind: "1 image %d×%d" % shape[2:] for kind, shape in STD.items()},
             ocr_std="1 page", ocr_own="1 page", vllm_ocrvl="1 image", ocrvl_ov="1 image", ocr_vl="1 page", ocr_vlov="1 page")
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


def whole_pipeline(folder, target, kind):
    """A whole OCR pipeline; one request is one page (render) or one picture (ocr). ocrvl_ov is
    the recogniser alone, for the split PaddleOCR-VL: its url is what the layout process calls."""
    if kind in ("ocr_vl", "ocr_vlov", "ocrvl_ov"):  # in their own environment and process
        import paddle_vl
        import std_ocr
        weights = folder.parent
        home, (layout, args) = paddle_vl.home(weights), paddle_vl.backend(folder, target, kind)
        worker = std_ocr.Worker(home/"venv"/"bin"/"python", home/"paddlex", home, layout, *args,
                                script=paddle_vl.__file__)
        if kind == "ocrvl_ov":
            return recogniser(worker)

        def vl(request):
            answer = worker.ask(request)
            if "error" in answer:
                raise ValueError(answer["error"])
            return answer
        return vl
    if kind == "ocr_std":  # runs under the official environment, in a process of its own
        import std_ocr
        home = folder.parent.parent/"official"
        worker = std_ocr.Worker(std_ocr.Pool.python(home), home/"paddlex", target, folder)

        def official(request):
            answer = worker.ask(request)
            if "error" in answer:
                raise ValueError(answer["error"])
            return answer
        return official

    import cv2
    import numpy as np
    import openvino as ov

    import ocr
    from campus import Trace
    core = ov.Core()
    models = {key: core.compile_model(str(folder/key/"1"/"model.xml"), target) for key in ("det", "rec")}
    charset = folder/"inference.yml"
    if not charset.is_file():
        charset = folder.parent/"inference.yml"
    config = dict(charset=str(charset), local={key: (lambda model: lambda x: model([x])[0])(model)
                                               for key, model in models.items()})

    def own(request):
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".png") as sent:
            if "png" in request:
                sent.write(base64.b64decode(request["png"]))
                sent.flush()
            trace = Trace()
            text = ocr.recognize(Path(request.get("image", sent.name)), config, trace, full=True)
        return dict(text=text, spent={key: [trace.counts.get(key, 0), trace.get(key, 0)] for key in models})
    return own


def recogniser(worker):
    """A single picture to the OpenVINO recogniser a worker serves, asked as the vLLM one is."""
    import httpx

    import vllm_pooling
    url = worker.ready["url"]

    def read(png):
        # the inference thread answers a RuntimeError and goes on; anything else would end it
        try:
            reply = httpx.post(url+"/chat/completions", json=vllm_pooling.ocr_body(png), timeout=120,
                               trust_env=False)
            return reply.raise_for_status().json()["choices"][0]["message"]["content"]
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("Recogniser failed") from exc
    read.url, read.worker = url, worker
    return read


def load(folder, target, kind, graphs=None):
    """`graphs(name)` gives the callables of graphs something else serves (ovms_extra), in place of
    compiling them here; "pair" is the reranker's two-picture graph."""
    if kind in PIPES or kind == "ocrvl_ov":
        return whole_pipeline(Path(folder), target, kind)
    import numpy as np
    import openvino as ov
    from tokenizers import Tokenizer

    folder, core = Path(folder), ov.Core()
    if kind == "whisper":
        import openvino_genai as genai
        pipeline = genai.WhisperPipeline(str(folder), target, **(npu.config() if target == "NPU" else {}))

        def transcribe(data):
            with wave.open(io.BytesIO(base64.b64decode(data))) as clip:
                if (clip.getframerate(), clip.getnchannels(), clip.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Expected 16 kHz mono PCM16")
                audio = np.frombuffer(clip.readframes(clip.getnframes()), np.int16) / 32768
            return str(pipeline.generate(audio.astype("float32").tolist(), max_new_tokens=440))
        return transcribe
    def graph(g):
        if graphs:
            return graphs(g)
        path = folder/g/"1"/"model.xml"
        if target != "NPU":
            return core.compile_model(str(path), target)
        if kind.startswith("vl_") and g in ("vision", "image"):  # exported with static shapes
            return core.compile_model(str(path), "NPU", npu.config())
        if kind.startswith("vl_"):  # input_ids [1, LENGTH] and last_idx [1]
            return npu.compile_static(core, path, lambda name, rank: [1] if rank == 1 else [1, LENGTH])
        return npu.compile_static(core, path, lambda name, rank: [1, 3, 224, 224] if g == "vision" else [1, 64])

    models = {g: graph(g) for g in MODELS[kind][3]}
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))

    def unit(vector):
        return (vector / np.linalg.norm(vector)).astype("float32").tolist()

    table = None
    if kind.startswith("vl_") and qwen_vl.takes_pictures(folder, kind):
        models.update({g: graph(g) for g in ("vision", "image")})
        if kind == "vl_rerank":
            table = np.load(folder/"embed_tokens_fp16.npy", mmap_mode="r")

    def seen(data):
        if "vision" not in models:
            raise ValueError("This service takes words only")
        return models["vision"]([qwen_vl.pixels(data)])[0]

    if kind == "vl_embedding":
        def embed(texts):
            rows = []
            for text in texts:
                if isinstance(text, dict):
                    picture = seen(text["image"])
                    ids = tokenizer.encode(chat("Represent the user's input.", qwen_vl.PLACE),
                                           add_special_tokens=False).ids + [END]
                    tokens, where, last = qwen_vl.embed_inputs(ids)
                    rows.append(unit(models["image"]({"input_ids": tokens, "position_ids.1": where,
                                                      "vis_embeds": picture, "last_idx": last})[0][0]))
                    continue
                prompt = chat("Represent the user's input.", text)
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids + [END]
                rows.append(unit(models["text"](fit(ids, 6))[0][0]))
            return rows
        return embed

    if kind == "vl_rerank":
        def pair():  # compiled when a picture is first compared with a picture
            if "pair" not in models and graphs:
                models["pair"] = graphs("pair")
            if "pair" not in models:
                graph_ = core.read_model(str(folder/"image"/"1"/"model.xml"))
                graph_.reshape({port.get_any_name(): [qwen_vl.PAIR_LENGTH if d == qwen_vl.RERANK_LENGTH else d
                                                      for d in (x.get_length() for x in port.partial_shape)]
                                for port in graph_.inputs})
                models["pair"] = core.compile_model(graph_, target, npu.config() if target == "NPU" else {})
            return models["pair"]

        def rank(query, docs):
            asked = seen(query["image"]) if isinstance(query, dict) else None
            words = query if asked is None else qwen_vl.PLACE
            scores = []
            for i, doc in enumerate(docs):
                pictures = [] if asked is None else [asked]
                if isinstance(doc, dict):
                    pictures.append(seen(doc["image"]))
                body = qwen_vl.PLACE if isinstance(doc, dict) else doc
                prompt = chat(SYSTEM, f"<Instruct>: {INSTRUCT}<Query>:{words}\n<Document>:{body}")
                ids = tokenizer.encode(prompt, add_special_tokens=False).ids
                if not pictures:
                    logit = float(models["text"](fit(ids, 5))[0].ravel()[0])
                else:
                    if len(pictures) == 1:
                        ids, model = qwen_vl.shorten(ids, qwen_vl.RERANK_LENGTH), models["image"]
                    else:
                        model = pair()
                    embeds, where, deep, last = qwen_vl.rerank_inputs(ids, table, *pictures)
                    logit = float(model({"inputs_embeds": embeds, "position_ids": where,
                                         "ds": deep, "last_idx": last})[0].ravel()[0])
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
    if kind in PIPES:
        return len(args) == 1 and isinstance(args[0], dict) and args[0].get("op") in ("ocr", "render")
    if kind in ("whisper", "ocrvl_ov"):
        return len(args) == 1 and isinstance(args[0], str)
    def inputs(value, limit):  # words, or dict(image=<base64 file>) for a picture
        return (isinstance(value, list) and len(value) <= limit
                and all(texts([v], 1) or isinstance(v, dict) and set(v) == {"image"}
                        and isinstance(v["image"], str) for v in value))

    if kind == "vl_embedding":
        return len(args) == 1 and inputs(args[0], 32)
    if kind == "vl_rerank":
        return len(args) == 2 and inputs(args[:1], 1) and inputs(args[1], 32)
    return (len(args) == 2 and texts(args[0], 32) and isinstance(args[1], list) and len(args[1]) <= 8
            and all(isinstance(i, str) for i in args[1]))


def sample(kind, data=None, pictures=True):
    """Arguments and a check of the reply for one request made from a test input file."""
    value = (data or testdata.load(kind))["value"]
    if kind in ("vllm_ocrvl", "ocrvl_ov"):
        return (base64.b64encode(value).decode(),), lambda r: isinstance(r, str) and bool(r.strip())
    if kind in PIPES:
        return (dict(op="ocr", png=base64.b64encode(value).decode()),), lambda r: isinstance(r.get("text"), str)
    if kind in STD:
        return (value,), lambda r: r.ndim >= 2 and r.size > 0
    if kind == "whisper":
        return (base64.b64encode(value).decode(),), lambda r: isinstance(r, str) and bool(r.strip())
    # a Qwen3-VL model is tested on words and a picture: a page of text joins the inputs
    picture = [dict(image=base64.b64encode(testdata.picture()).decode())] if kind in VL_KINDS and pictures else []
    if kind in ("vl_embedding", "vllm_embedding", "vllm_vl_embedding"):
        size = 1024 if kind == "vllm_embedding" else 2048
        value = list(value)+picture
        return (value,), lambda r: len(r) == len(value) and all(len(v) == size for v in r)
    if kind in ("vl_rerank", "vllm_rerank", "vllm_vl_rerank"):
        query, docs = value
        docs = list(docs)+picture
        return (query, docs), lambda r: sorted(i for i, _ in r) == list(range(len(docs)))
    text, image = value
    return (([text], [image]),
            lambda r: len(r["text"]) == len(r["image"]) == 1 and len(r["image"][0]) == 768)


async def invoke(api, kind, data=None, pictures=True):
    """One request; returns how many units of work it carried."""
    args, check = sample(kind, data, pictures)
    if not check(await api.native[kind].infer(*args)):
        raise InputError("模型输出异常 / Unexpected output")
    if kind in ("vl_rerank", "vllm_rerank", "vllm_vl_rerank"):
        return len(args[1])
    return len(args[0]) if kind in ("vl_embedding", "vllm_embedding", "vllm_vl_embedding") else 1
