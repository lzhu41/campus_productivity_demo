"""The official PaddleOCR pipeline (PaddleX), with inference done by this demo's model services.

Rendering, pre- and post-processing, batching and the order of the steps are the package's own
code. Only the call that runs a model is replaced by a request to the service that holds it.

Two halves: run as a program under the official environment (it needs paddleocr) it serves one
request per input line; imported by the workbench, Pool starts and talks to such programs.
"""
import json
import os
import queue
import subprocess
import sys
import time
from pathlib import Path

# service kind -> (model folder, official model name)
MODELS = {
    "std_doc_ori": ("doc_ori", "PP-LCNet_x1_0_doc_ori"),
    "std_unwarp": ("unwarp", "UVDoc"),
    "std_det": ("det", "PP-OCRv5_mobile_det"),
    "std_line_ori": ("line_ori", "PP-LCNet_x1_0_textline_ori"),
    "std_rec": ("rec", "PP-OCRv5_mobile_rec"),
}
# service kind -> the stage a build counts it under
STAGE = {"std_doc_ori": "doc_ori", "std_unwarp": "unwarp", "std_det": "det",
         "std_line_ori": "line_ori", "std_rec": "rec"}


def build():
    """The general OCR pipeline with its default modules; PP-OCRv5 mobile as the OCR pair."""
    from paddleocr import PaddleOCR
    return PaddleOCR(text_detection_model_name=MODELS["std_det"][1],
                     text_recognition_model_name=MODELS["std_rec"][1],
                     device="cpu", enable_mkldnn=False)


def predictors(ocr):
    """The five model wrappers inside the pipeline, by service kind."""
    def reach(node, name):
        while not hasattr(node, name):
            node = getattr(node, "_pipeline", None) or node._predictor
        return node
    line = reach(ocr.paddlex_pipeline, "text_det_model")
    pre = reach(line.doc_preprocessor_pipeline, "doc_ori_classify_model")
    found = dict(std_doc_ori=pre.doc_ori_classify_model, std_unwarp=pre.doc_unwarping_model,
                 std_det=line.text_det_model, std_line_ori=line.textline_orientation_model,
                 std_rec=line.text_rec_model)
    return {kind: reach(model, "runner") for kind, model in found.items()}


def table(pairs):
    """The service's (probability, index) per step as the score table the official decoder reads."""
    import numpy as np
    index = pairs[..., 1].astype("int64")
    scores = np.zeros((*index.shape, int(index.max())+1), dtype="float32")
    np.put_along_axis(scores, index[..., None], pairs[..., :1], axis=-1)
    return scores


def serve(local=None):
    """local=(device, folder of the converted models) runs the models in this process: the whole
    pipeline as one service. Otherwise every model call goes to its own service."""
    import base64
    import tempfile

    import httpx
    import numpy as np
    from paddlex.inference.common.batch_sampler import ImageBatchSampler
    from paddlex.inference.utils.pdfium_lock import pdfium_lock

    from ocr import run as call
    reply = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever the libraries print must not mix into the replies
    ocr = build()
    urls, spent = {}, {}
    client = httpx.Client(timeout=120, trust_env=False)

    def runner(kind):
        def model(x):
            start = time.perf_counter()
            out = call(client, urls[kind], x[0])
            calls = spent.setdefault(STAGE[kind], [0, 0.0])
            calls[0] += 1
            calls[1] += (time.perf_counter()-start)*1000
            return [table(out) if kind == "std_rec" else np.array(out)]
        return model

    def inside(kind, compiled):
        def model(x):
            start = time.perf_counter()
            out = np.array(compiled(np.ascontiguousarray(x[0], dtype="float32"))[0])
            calls = spent.setdefault(STAGE[kind], [0, 0.0])
            calls[0] += 1
            calls[1] += (time.perf_counter()-start)*1000
            return [table(out) if kind == "std_rec" else out]
        return model

    if local:
        import openvino as ov
        core, (device, folder) = ov.Core(), local
        for kind, holder in predictors(ocr).items():  # a model the device cannot take ends the start
            holder.runner = inside(kind, core.compile_model(
                str(Path(folder)/MODELS[kind][0]/"1"/"model.xml"), device, {"INFERENCE_PRECISION_HINT": "f32"}))
    else:
        for kind, holder in predictors(ocr).items():
            holder.runner = runner(kind)
    if sys.platform == "linux":  # the package's own models are dropped by now; return their memory
        import ctypes
        import gc
        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    print(json.dumps(dict(ready=True)), file=reply, flush=True)
    reader = ImageBatchSampler().pdf_reader  # the pipeline's own, with its scale and limits
    document, opened = None, None
    for line in sys.stdin:
        request = json.loads(line)
        spent.clear()
        try:
            if request["op"] == "render":
                import cv2
                if opened != request["pdf"]:
                    document, opened = reader.load(request["pdf"]), request["pdf"]
                # one page at a time with the reader's own renderer; its read() renders the whole
                # file and, given a path, locks itself up
                with pdfium_lock:
                    page = document[request["page"]-1]
                    picture = reader._backend._render_page(page, page_index=request["page"])
                    page.close()
                cv2.imwrite(request["out"], picture)
                answer = {}
            else:
                urls.clear()
                urls.update(request.get("urls", {}))
                with tempfile.NamedTemporaryFile(suffix=".png") as sent:
                    if "png" in request:
                        sent.write(base64.b64decode(request["png"]))
                        sent.flush()
                    result = next(iter(ocr.predict(request.get("image", sent.name))))
                answer = dict(text="\n".join(result["rec_texts"]))
        except Exception as exc:  # the caller reports it against the page
            answer = dict(error=f"{type(exc).__name__}: {exc}"[:300])
        print(json.dumps(dict(answer, spent=spent), ensure_ascii=False), file=reply, flush=True)


class Worker:
    def __init__(self, python, cache, *local, script=__file__):
        env = dict(os.environ, PADDLE_PDX_CACHE_HOME=str(cache), PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK="True")
        with (Path(python).parents[2]/"worker.log").open("w") as log:
            self.process = subprocess.Popen([str(python), str(Path(script).resolve()), *map(str, local)], env=env, text=True,
                                            encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=log)
        self.ready = self.reply()

    def reply(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("官方流水线进程退出 / Official pipeline process exited")
        return json.loads(line)

    def ask(self, request):
        self.process.stdin.write(json.dumps(request)+"\n")
        self.process.stdin.flush()
        return self.reply()

    def close(self):
        self.process.stdin.close()
        try:
            self.process.wait(10)
        except subprocess.TimeoutExpired:
            self.process.kill()


class Pool:
    """As many workers as pages are recognised at the same time; each loads the pipeline once."""

    def __init__(self, home, size=1):
        self.home, self.idle = Path(home), queue.Queue()
        self.workers = []
        for _ in range(size):
            self.idle.put(None)

    @staticmethod
    def python(home):
        return Path(home)/"venv"/"bin"/"python"

    def ask(self, request):
        worker = self.idle.get()
        try:
            if worker is None or worker.process.poll() is not None:
                worker = Worker(self.python(self.home), self.home/"paddlex")
                self.workers.append(worker)
            answer = worker.ask(request)
        finally:
            self.idle.put(worker)
        if "error" in answer:
            raise RuntimeError(answer["error"])
        return answer

    def close(self):
        for worker in self.workers:
            worker.close()


if __name__ == "__main__":
    serve(tuple(sys.argv[1:3]) or None)
