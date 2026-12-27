"""Models on the NPU. It compiles static shapes only, so each graph is fixed to one input size
before compiling; the sizes are the ones the CPU and GPU services already pad to, or 512 tokens.

Only what was compared with the CPU on a Core Ultra NPU is offered (2026-12-28). Left out: the
PP-OCRv5 mobile det (FP16 marks three times as much text, INT8 overlaps 0.88 only) and the server
det INT8 (does not compile).
"""
from pathlib import Path

LENGTH = 512
CACHE = str(Path.home()/".cache"/"campus-npu")  # a first compile takes minutes; later ones reuse it
DET = ("ppocrv5-server",)  # the detectors that agree with the CPU


def config():
    Path(CACHE).mkdir(parents=True, exist_ok=True)
    return dict(CACHE_DIR=CACHE)


def compile_static(core, path, shape):
    """`shape(name, rank)` gives the size of each input."""
    model = core.read_model(str(path))
    model.reshape({port: shape(port.get_any_name(), port.partial_shape.rank.get_length()) for port in model.inputs})
    return core.compile_model(model, "NPU", config())


def encode(tokenizer, text, pair=None):
    """Arrays of LENGTH tokens; a longer text loses its end but keeps the closing token."""
    import numpy as np
    found = tokenizer.encode(text, pair) if pair is not None else tokenizer.encode(text)
    ids, types = list(found.ids), list(found.type_ids)
    if len(ids) > LENGTH:
        ids, types = ids[:LENGTH-1]+ids[-1:], types[:LENGTH-1]+types[-1:]
    size = len(ids)
    pad = next((tokenizer.token_to_id(t) for t in ("<pad>", "[PAD]") if tokenizer.token_to_id(t) is not None), 0)
    one = lambda values, fill: np.array([values+[fill]*(LENGTH-size)], dtype=np.int64)
    return dict(input_ids=one(ids, pad), attention_mask=one([1]*size, 0), token_type_ids=one(types, 0),
                position_ids=np.arange(LENGTH, dtype=np.int64)[None])


def load(folder, kind):
    """The resident models that the other devices run through GenAI or take any shape."""
    import numpy as np
    import openvino as ov
    core, folder = ov.Core(), Path(folder)
    if kind in ("det", "rec"):
        shape = [1, 3, 960, 736] if kind == "det" else [1, 3, 48, 320]
        model = compile_static(core, folder/"model.xml", lambda name, rank: shape)
        return lambda tensor: model([tensor])[0]
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    model = compile_static(core, folder/"openvino_model.xml", lambda name, rank: [1, LENGTH])
    names = [port.get_any_name() for port in model.inputs]

    def run(text, pair=None):
        arrays = encode(tokenizer, text, pair)
        return model({name: arrays[name] for name in names})[0]

    if kind == "rerank":
        def rank(query, texts):
            scores = [(i, float(1/(1+np.exp(-run(query, text).ravel()[0])))) for i, text in enumerate(texts)]
            return sorted(scores, key=lambda item: -item[1])
        return rank

    def embed(texts):  # BGE: the first token's state, normalized
        rows = []
        for text in texts:
            vector = run(text)[0][0]
            rows.append((vector/np.linalg.norm(vector)).astype("float32").tolist())
        return rows
    return embed
