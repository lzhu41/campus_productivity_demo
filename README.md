# 校园助手 Phase 1 · Case 1

独立的 Python 3.11+ asyncio 客户端，不依赖 EC-RAG，不部署模型。请从项目根目录运行。

## 离线演示（纯标准库，不代表模型性能）

```sh
python campus.py build --mode demo
python campus.py ask --mode demo --text "2030-04-08 有什么课，要准备什么？"
python campus.py ask --mode demo --requests 8 --concurrency 2
python -m unittest
```

所有样例均为虚构。预期看到 14:00 星舟实验课、蓝色记录本和护目镜，以及日程和文档引用。
demo 只做日期匹配（缺省 2030-04-08）、字符二元组余弦检索、重合度排序和摘录，不调用网络、FAISS 或语音模型。

## 外部服务模式

建议使用 Python 3.12 虚拟环境。安装 `python -m pip install -r requirements.txt`，
复制 `p1.example.toml` 为 `p1.local.toml`，填写经授权的完整 POST URL 和服务实际模型名。
设备字段仅记录部署目标，不负责绑定硬件。可选 Bearer 令牌只通过环境变量
`P1_DOC_KEY`、`P1_QUERY_KEY`、`P1_RERANK_KEY`、`P1_LLM_KEY`、`P1_ASR_KEY` 提供。

```sh
python campus.py build --mode external --docs samples/docs
python campus.py ask --mode external --calendar samples/calendar.json --text "2030-04-08 有什么课，要准备什么？"
python campus.py ask --mode external --audio question.wav --requests 4 --concurrency 2
```

1. 递归读取 UTF-8（含 BOM）TXT、MD、Markdown。首层目录为类别，根目录为 default；日期取文件名首个 YYYY-MM-DD，否则取本地修改日期。保留相对来源和块号。按空行分段，长段每块 400 字符、重叠 40。每批最多 32 块送 iGPU 文档端点，归一化并持久化为 FAISS IndexFlatIP。
2. 文本直接输入；音频用 CPU Whisper large v3 turbo，兼容 OpenAI transcription 的 multipart `model,file`，返回 `text`。`--ocr` 仅预留 PP-OCRv5，素材和接口待补。
3. B70 Qwen3.6-27B-AWQ 使用非流式 OpenAI chat completions。请关闭思考输出，首次必须仅返回 `{"tool":"calendar","date":"2030-04-08"}` 格式。客户端只按日期读取一次本地 JSON 日程数组（字段见样例），不执行任意工具。第二次生成检索词。
4. CPU 查询和 iGPU 文档使用独立 OpenAI embeddings 端点，均为 BGE-large-zh-v1.5，输入 `model,input`，返回 `data[].index,embedding`。保持向量空间一致，查询前缀只添加一次。召回最多 10 块；iGPU BGE reranker 接收 `model,query,documents,top_n`，返回按相关度降序的 `results[].index`（从 0 开始）。取最多 3 块交给第三次 LLM 回答，客户端校验引用编号并补充来源，不验证事实。

## 计时与数据边界

`--requests` 为同一输入的总请求数，`--concurrency` 为同时在途上限。建库打印总毫秒；
问答逐请求输出各阶段和 total（毫秒，含网络，排除排队、加载索引和打印），
追加到 `.local/<模式>/timings.jsonl`，只记录随机 ID、模式、耗时和成功状态。失败不回退模拟，批次遇错取消其余任务。

`--store` 可替换 `.local`。仅加载可信本地索引；清单包含原文和来源，旧 FAISS 文件在重建后保留。
不要同时对同一目录建库，语料或模型改变后重建。终端可能显示原文和文件名。
外部模式会发送文档、问题、日程或音频到配置的服务，仅在获授权后使用。真实数据、服务配置、凭据、输出、索引及日志均应留在版本库外，不要覆盖受跟踪的合成样例。
