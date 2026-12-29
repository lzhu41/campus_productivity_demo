"""PaddleOCR-VL 1.8: the official document pipeline (PaddleX) as one service.

Layout analysis (PP-DocLayoutV4) runs on the CPU inside this process. The recognition model
runs on the B70 in a vLLM server, or on an Intel GPU through OpenVINO; the pipeline reaches both
the same way, through the chat interface it uses for a vLLM server. Deployed whole on an Intel
GPU the model is loaded in this process. Split, the layout process (on the CPU) forwards each
page's requests to the recogniser named with that page: the vLLM server, or a second process of
this program that only serves the OpenVINO model.
OpenVINO GenAI has no support for this model yet: the model class is the one from
github.com/zhaohb/paddleocr_vl_ov, checked out at OV_COMMIT into <home>/ov_repo.

The second deployment (backend "zhaohb") is that repository's own OpenVINO pipeline as a
whole: its layout model (PP-DocLayoutV3 as OpenVINO IR, not V4) and batched recognition.

Run as a program under <home>/venv it serves one request per input line, like std_ocr.py.
"""
import base64
import io
import json
import os
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NAME = "PaddleOCR-VL-1.8-0.9B"
OV_COMMIT = "598857c1272c2b7224109ad4573974f7d4cc260f"
MAX_TOKENS = 4096
BATCH = 8  # regions of a page recognised together by zhaohb's pipeline
# <weights>/paddleocr-vl holds these; the vLLM copy sits with the other vLLM models
OV_MODEL, LAYOUT = "base", "PP-DocLayoutV4"
OV_LAYOUT = "PP-DoclayoutV3-ov/DocLayoutV3.xml"  # zhaohb's pipeline


def home(weights):
    """The environment of both pipelines: venv and ov_repo."""
    return Path(weights).parent/"private"/"paddleocr-vl"


def installed(weights):
    return (home(weights)/"venv"/"bin"/"python").is_file()


def backend(folder, target, kind):
    """The layout model and the serve() arguments of a service; target is an OpenVINO device, or
    CPU for the layout process of the split official pipeline."""
    folder = Path(folder)
    if kind == "ocr_vlov":
        return folder/OV_LAYOUT, ("zhaohb", folder/OV_MODEL, target)
    if kind == "ocrvl_ov":
        return folder/LAYOUT, ("server", folder/OV_MODEL, target)
    if target == "CPU":
        return folder/LAYOUT, ("proxy",)
    return folder/LAYOUT, ("ov", folder/OV_MODEL, target)


def local_server(home, folder, device, spent):
    """The OpenVINO model behind the two requests the pipeline's vLLM client makes."""
    import openvino as ov
    from PIL import Image
    sys.path.insert(0, str(Path(home)/"ov_repo"))
    from paddleocr_vl_openvino.paddleocr_vl.ov_paddleocr_vl import OVPaddleOCRVLForCausalLM
    model = OVPaddleOCRVLForCausalLM(core=ov.Core(), ov_model_path=str(folder), device=device,
                                     llm_int4_compress=False, vision_int8_quant=False,
                                     llm_int8_compress=False, llm_int8_quant=False)
    tokens = model.tokenizer
    lock = threading.Lock()  # one model, one request at a time

    def generate(messages, limit):
        parts = []
        for part in messages[-1]["content"]:
            if part["type"] == "image_url":
                data = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
                parts.append(dict(type="image", image=Image.open(io.BytesIO(data)).convert("RGB")))
            else:
                parts.append(dict(type="text", text=part["text"]))
        with lock:
            answer, _ = model.chat(messages=[dict(role="user", content=parts)], generation_config=dict(
                bos_token_id=tokens.bos_token_id, eos_token_id=tokens.eos_token_id,
                pad_token_id=tokens.pad_token_id, max_new_tokens=limit, do_sample=False))
        return answer if isinstance(answer, str) else answer[0]

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def send(self, status, body):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.send(200, dict(object="list", data=[dict(id=NAME, object="model")]))

        def do_POST(self):
            try:
                asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                limit = asked.get("max_completion_tokens") or asked.get("max_tokens") or MAX_TOKENS
                start = time.perf_counter()
                text = generate(asked["messages"], limit)
                count(spent, "vlm", start)
                self.send(200, dict(id="ocr", object="chat.completion", created=int(time.time()), model=NAME,
                                    choices=[dict(index=0, finish_reason="stop",
                                                  message=dict(role="assistant", content=text))]))
            except Exception as exc:
                print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self.send(500, dict(error=dict(message=f"{type(exc).__name__}: {exc}"[:300])))

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1"


def forwarder(target):
    """A local stand-in for the recognition server, so that the pipeline keeps one address while
    the recogniser may change. Requests go on to target["url"], at most target["gate"] at a time."""
    import httpx
    client = httpx.Client(timeout=600, trust_env=False)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def forward(self, method):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                if not target.get("url"):
                    raise RuntimeError("no recognition service")
                with target["gate"]:
                    got = client.request(method, target["url"]+self.path.removeprefix("/v1"), content=body,
                                         headers={"Content-Type": "application/json"})
                status, raw = got.status_code, got.content
            except Exception as exc:
                print(f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                status, raw = 503, json.dumps(dict(error=dict(message="识别服务不可用 / Recogniser unavailable"))).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.forward("GET")

        def do_POST(self):
            self.forward("POST")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}/v1"


def count(spent, stage, start):
    calls = spent.setdefault(stage, [0, 0.0])
    calls[0] += 1
    calls[1] += (time.perf_counter()-start)*1000


def official(home, layout, backend, args, spent, target):
    from paddleocr import PaddleOCRVL
    local = backend == "ov"
    url = local_server(home, args[0], args[1], spent) if local else forwarder(target)
    pipeline = PaddleOCRVL(pipeline_version="v1.8", layout_detection_model_dir=str(layout), device="cpu",
                           enable_mkldnn=False, vl_rec_backend="vllm-server", vl_rec_server_url=url,
                           vl_rec_api_model_name=NAME, vl_rec_max_concurrency=1 if local else 16)
    return lambda image: next(iter(pipeline.predict(image)))


def optimized(home, layout, folder, device):
    """zhaohb's pipeline; returns (picture or page -> its result)."""
    sys.path.insert(0, str(Path(home)/"ov_repo"))
    from paddleocr_vl_openvino.paddleocr_vl_pipeline.ov_paddleocr_vl_pipeline import PaddleOCRVL
    pipeline = PaddleOCRVL(layout_model_path=str(layout), vlm_model_path=str(folder), vlm_device=device,
                           layout_device="CPU", layout_precision="fp16", vision_int8_quant=False,
                           llm_int8_compress=False, llm_int8_quant=False, llm_int4_compress=False)
    return lambda image: next(iter(pipeline.predict(image, layout_threshold=0.3, use_chart_recognition=False,
                                                    vlm_batch_size=BATCH)))


FIGURES = ("image", "chart")  # layout labels of the regions that are pictures rather than writing


def figure_boxes(result):
    """[[left, top, right, bottom]] of the pictures and charts the layout model found on a page,
    or None when the result does not say (the caller then falls back to embedded bitmaps)."""
    try:
        blocks = result.json["res"]["parsing_res_list"]
        return [[int(v) for v in block["block_bbox"]] for block in blocks if block["block_label"] in FIGURES]
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def serve(home, layout, backend, *args):
    """The official pipeline with backend "ov" (args: model folder, device) or "proxy" (each request
    names its recogniser, rec_url and concurrency); zhaohb's pipeline with backend "zhaohb"; or
    only the OpenVINO recogniser with backend "server" (args: model folder, device)."""
    reply = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # whatever the libraries print must not mix into the replies
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    spent, target = {}, {}
    if backend == "server":
        url = local_server(home, *args, spent)
        print(json.dumps(dict(ready=True, url=url)), file=reply, flush=True)
        for _ in sys.stdin:  # serve until the service process closes the pipe
            pass
        return
    if backend == "zhaohb":
        parse = optimized(home, layout, *args)
    else:
        parse = official(home, layout, backend, args, spent, target)
    print(json.dumps(dict(ready=True)), file=reply, flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        spent.clear()
        try:
            if backend == "proxy":
                target.update(url=request.get("rec_url"),
                              gate=threading.BoundedSemaphore(request.get("concurrency") or 1))
            with tempfile.NamedTemporaryFile(suffix=".png") as sent:
                if "png" in request:
                    sent.write(base64.b64decode(request["png"]))
                    sent.flush()
                result = parse(request.get("image", sent.name))
            markdown = result.markdown
            answer = dict(text=markdown["markdown_texts"] if isinstance(markdown, dict) else str(markdown),
                          figures=figure_boxes(result))
        except Exception as exc:  # the caller reports it against the page
            answer = dict(error=f"{type(exc).__name__}: {exc}"[:300])
        print(json.dumps(dict(answer, spent=spent), ensure_ascii=False), file=reply, flush=True)


if __name__ == "__main__":
    serve(*sys.argv[1:])
