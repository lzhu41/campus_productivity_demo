"""Warm, synthetic-only P1 benchmarks, with independent monitoring for each batch."""
import argparse
import asyncio
import json
import subprocess
import sys
import time
import tomllib
from contextlib import redirect_stdout
from pathlib import Path

import httpx

from campus import build, run
from services import External, Extractive


QUESTION = "2030-04-08 的项目评审会议几点开始，需要准备什么？"


async def compare(args):
    cfg = tomllib.loads(args.config.read_text("utf-8-sig"))
    args.store.mkdir(parents=True, exist_ok=False)
    args.text, args.calendar = QUESTION, Path("samples/office.json")
    args.audio = args.ocr = None
    args.action = "ask"
    cls = External if args.mode == "external" else Extractive
    async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
        api = cls(cfg, client)
        store = args.store / args.mode
        count = await build(Path("samples/office"), store, api)
        if count != 11:
            raise ValueError("Expected 11 synthetic chunks")
        args.concurrency, args.requests = 1, 2
        with (args.store / "warmup.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
            await run(args, api)
        args.requests = args.samples
        for interval in args.intervals:
            for args.concurrency in (1, 2, 4):
                key = f"{interval}-{args.concurrency}"
                raw = args.store / (key + ".jsonl")
                monitor = None
                if interval:
                    monitor = subprocess.Popen([sys.executable, "monitor.py", "--interval", str(interval),
                                                "--perf", args.perf, "--output", str(raw)])
                    await asyncio.sleep(2.2)
                try:
                    start = time.time_ns()/1e6
                    with (args.store / (key+".log")).open("w", encoding="utf-8") as log, redirect_stdout(log):
                        try:
                            stats = await run(args, api)
                        except SystemExit as exc:
                            if exc.code != 1:
                                raise
                            stats = None
                    end = time.time_ns()/1e6
                    if monitor:
                        await asyncio.sleep(1.1)
                        if monitor.poll() is not None:
                            raise RuntimeError("监控进程提前退出")
                finally:
                    if monitor:
                        monitor.terminate()
                        monitor.wait(timeout=12)
                lines = (args.store / (key+".log")).read_text("utf-8").splitlines()
                stats = stats or json.loads(lines[-1])
                records = (store / "timings.jsonl").read_text("utf-8").splitlines()[-args.requests:]
                batch = dict(mode=args.mode, model=cfg["llm"]["model"] if args.mode == "external" else None,
                             interval=interval, concurrency=args.concurrency, start=start, end=end, stats=stats,
                             requests=[json.loads(line) for line in records])
                (args.store / (key+".json")).write_text(json.dumps(batch), "utf-8")
                print(key, stats["success"], stats.get("total"), stats["success_per_s"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["extract", "external"])
    parser.add_argument("--store", required=True, type=Path)
    parser.add_argument("--config", type=Path, default=Path("p1.local.toml"))
    parser.add_argument("--perf", default="perf")
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--intervals", nargs="+", type=int, default=[0, 200, 1000])
    args = parser.parse_args()
    if args.samples < 4 or any(0 < i < 100 or i < 0 for i in args.intervals):
        parser.error("至少 4 个请求，采样为 0 或 >=100 ms")
    asyncio.run(compare(args))
