"""Run one trusted OpenVINO IR on the main thread of a job-private process."""
import asyncio
import json
import sys
from pathlib import Path


def rank_pairs(rerank, query, texts):
    # This tokenizer IR cannot safely combine multi-document batches.
    scores = [(i, rerank(query, [text])[0][1]) for i, text in enumerate(texts)]
    return sorted(scores, key=lambda item: -item[1])


class Worker:
    async def start(self, folder, target, rerank):
        self.proc = await asyncio.create_subprocess_exec(
            sys.executable, str(Path(__file__).resolve()), str(folder), target,
            "rank" if rerank else "embed", stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=1024**2)
        if await self.receive() != "ready":
            raise RuntimeError("IR load failed")

    async def receive(self):
        line = await asyncio.wait_for(self.proc.stdout.readline(), 120)
        if not line:
            raise RuntimeError("IR worker exited")
        return json.loads(line)

    async def infer(self, *args):
        self.proc.stdin.write(json.dumps(args).encode()+b"\n")
        await self.proc.stdin.drain()
        return await self.receive()

    async def close(self):
        if not hasattr(self, "proc"):
            return
        self.proc.stdin.close()
        try:
            await asyncio.wait_for(self.proc.wait(), 5)
        except TimeoutError:
            self.proc.kill()
            await self.proc.wait()


if __name__ == "__main__":
    import resource
    import openvino_genai as genai

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    folder, target, kind = sys.argv[1:]
    if kind == "rank":
        from functools import partial
        call = partial(rank_pairs, genai.TextRerankPipeline(folder, target).rerank)
    else:
        call = genai.TextEmbeddingPipeline(folder, target).embed_documents
    print('"ready"', flush=True)
    for line in sys.stdin:
        print(json.dumps(call(*json.loads(line)), allow_nan=False), flush=True)
