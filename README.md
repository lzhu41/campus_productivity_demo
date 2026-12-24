# 日程与会议助手 Phase 1 · Case 1

独立的 Python 3.11+ asyncio 客户端，不依赖 EC-RAG。从项目根目录运行。

**独立预设对照报告**：使用同一批合成会议样例的 `CPU` 和 `UHD770` 两组工作台导出，每组包含 `-build.json`（一次示例建库）及 `-1.json`、`-2.json`、`-4.json`（使用本组索引，每组预热 1 次、正式 8 次，固定问题「2030-04-08 项目评审需要准备什么？」）。运行 `python presets.py render EXPORT_DIR presets.html` 离线生成，再用 `python presets.py serve presets.html` 在本机 8839 端口查看 `/report`、下载 `/download`。只接受完整成功批次，问题和生成设置须由采集者确认；不读取服务配置、不触发推理。原始导出与 HTML 均不进 Git。

| 模式 | 检索 | 规划、检索词、回答 |
|---|---|---|
| `demo` | 标准库字符匹配 | 规则，非模型成绩 |
| `extract` | OVMS BGE + FAISS + OVMS 重排 | 日期规则、日程标题、原文摘录，无 LLM |
| `external` | 同上 | 三次真实模型调用，最后一次可用 SSE |

运行 `python web.py`，打开 `http://127.0.0.1:8836/`。默认 demo 为离线规则模拟，不能作为真实性能。`--mode extract` 使用真实检索和规则摘录；`--mode external` 使用完整在线链路。默认内置索引和只读日程为合成办公样例。页面不能指定服务器路径，不写问答日志。

### 工作台操作

**离线与在线流程图**：两条箭头链独立于硬件拓扑，按后端阶段开始、结束、失败和跳过状态刷新。文本入口跳过语音；复用已加载索引时不重复计算建库。OCR 为包含检测和识别的总阶段，首字包含在回答中。短于轮询周期的步骤可直接显示完成。单独建库或问答不会伪造另一条链的执行。

**单模型 60 秒基准**：点击流程图的模型节点，在侧栏选择延迟（固定 1）或吞吐（1–4，受服务上限约束），点击「基准 / 60 s」。原生 GenAI 仅支持 1；并发请选常驻 OVMS 或 vLLM。「快测」仍为 3 次。两者使用相同合成输入。60 秒模式先检查服务、按需加载、预热 1 次，之后以单调时钟计时，每个工作协程完成后立即补发，到期或点击停止后不再发新请求，等待在途请求结束。超出 60 秒部分为尾时。成功 req/s 与模型单位/s 均按成功数或成功工作量除以实际测量墙钟秒数（含失败等待及尾时，不含加载、预热）。P50/P95 取成功请求最近秩，LLM TTFT 为成功样本均值，TPS 使用服务返回的输出 token。轮询仅展示在途与最近 5 条正式请求，下载 JSON 包含全部请求和预热标记。

**节点配置**：Offline / Online 两排节点是唯一的逐项编辑入口。点击或 Tab 聚焦后按 Enter / 空格打开侧栏，Esc 关闭并返回节点。模型与引擎选择即时写入草稿，固定工具只显示说明。预设与当前组合不一致时标记「自定义」。运行和历史结果只读；可返回原草稿，或「复制配置到草稿」后修改。复制仅保留路由，不复制旧耗时。跳过或复用的节点显示配置，不代表本次执行过推理。

**实时负载**：四条折线共用最近 30 秒时轴，悬停对齐原始点与阶段轨。实时接口按物理核求和：每个 P 核先平均其 SMT 线程，再分别合计 P 和 E。每核 100%，上限随物理核数变化；i7-13700 的 P、E 各为 0–800%，两块 GPU 各为 0–100%。缺任一物理核样本时该组留空。原始日志与历史报告仍保留原组均值。内存卡区分系统、共享核显与独立显存。展开可看频率、实际采样间隔、带宽、逐核明细与 N/A 原因。

**启动整个 Pipeline**：先选模型与精度，再选引擎与设备。选「内置样例」会用当前文档编码器临时建库；选会话索引则校验并复用。需直接用文件时，在「离线建库」选文件、勾选授权及「整链路使用这些文件」，优先于索引下拉框。临时库在加载到内存后删除；需要多次复用请点「上传建库」。文档和查询编码器的模型及精度必须一致；「仅问答」不会重建内置 INT8 库。拓扑显示冻结路由，▶ 标记后端当前阶段，运行中修改只影响下一任务。建库与在线时延分列。

「测速 / Test」只调用该行模型，不使用上传资料。服务检查和原生子进程冷加载单列；预热 1 次后测量 3 次，P50/P95 取热样本最近秩，吞吐按热样本合计工作量除以合计调用时长（含本机传输），不含冷加载。LLM 单测均用独立流式提示，TTFT 为热样本平均，TPS 包括首字等待。OCR 用固定张量，ASR 使用部署方专备 `synthetic.wav`（16 kHz、单声道、43,208 帧）；这些是功能短测，不是基准报告。修改选择会清空行内旧结果，历史记录仍保留当时的模型与设备。

**模型发现**：在下文 `web.py` 命令追加 `--ir-root "$IR_ROOT" --hf-root "$HF_ROOT" --vl-root "$VL_ROOT"`，三个参数仅由管理员指定。清单合并受信配置中的服务、BGE IR、原始 HF 和 Qwen3-VL 权重；「刷新」重新读取，不扫描端口或展示目录。只对已适配的模型族和布局做发现，不加载任意代码或未经适配的权重。原始 HF、VL 子图仅列原因。BGE IR 目录布局为 `<IR_ROOT>/{bge-large-zh-v1.5,bge-reranker-base,bge-reranker-large}/{fp16,int8}/`，需完整模型与 tokenizer XML/BIN、config.json 和本地 `openvino-genai`（P1 使用 2026.5.1）。仅放置已核实的权重，禁止符号链接。原生 GenAI 为手动选项，使用任务独立 Linux 子进程；同一型号、精度和设备的文档与查询共用实例，原生精排逐对打分后排序，避免此版 tokenizer 批处理错误。基线和异构预设仍使用独立 OVMS 服务，不切换或重启现有容器。

1. 在图上方选「外围模型用 CPU」或「外围模型用 UHD 770」。两者均使用 OVMS，规划、检索词与最终回答共用 B70 vLLM，工具和 FAISS 使用 CPU。离线图共六步：解析 → OCR → 切块 → 文档向量 → 索引 → 持久化。点击 OCR，在同一侧栏切换检测（det）和识别（rec），分别选择已部署的模型与精度、引擎与设备，可混用 CPU 和核显。只有 OpenCV 预处理与拼接固定在 CPU。快测、60 秒延迟或吞吐基准只针对当前子模型，结果按任务保存在历史中。文档编码、ASR、查询编码和重排仍可单独修改。保存与恢复只在本浏览器存模型路由。每次提交冻结配置，服务失败不会换设备重试。
2. 点击「一键样例」，或勾选授权后上传 UTF-8 TXT/MD、PDF、PNG、JPEG。每次 1–4 文件、合计 ≤4 MiB、≤12 页、8 万字、256 块；文件名用中英文、数字、空格、点、括号、下划线或短横线。PDF 需 Linux `poppler-utils` 和 `prlimit`，逐页先取文本层，空文本页与图片用 PP-OCRv5（需 OCR 依赖和服务）。预处理有资源限制，不是系统级沙箱。上传引用日期为建库日期。
3. 成功后自动选择新索引，也可切回内置样例。提问如「2030-04-08 的项目评审会议几点开始，需要准备什么？」（1–200 字），或在真实模式选择单声道 PCM16 16 kHz WAV，最长 30 秒，语音将替代文本。上传不会修改合成日程。
4. 「并发测试」复用当前问答输入、索引和模型链。并发 1/2/4（受 `--max-concurrency` 限制），请求 1–24、预热 0–3。每个服务进程仅允许一个重任务，停止在阶段或批次边界生效，已发出的推理可能需等待。预热不计入统计；吞吐为成功请求数除以测量窗口秒数，P50/P95 为成功延迟最近秩，失败单列。点击每条请求看流程和明细，下载 JSON 含路由、模型、计数和时间戳，单问答还包含回答与引用。
5. 流程约每 350 ms 读取后端状态，短步骤可能直接显示完成。LLM 吞吐为服务报告的输出 token 数除以该阶段总秒数，不是纯解码速率；缺 usage 不估算。首字为第一个非空内容增量，包含在回答内。检测/识别分别累计 HTTP 推理调用时间，包含在 OCR 总耗时内。BGE 参数量按对应原始权重元素计，35B/A3B 为标称量；GB 按部署模型二进制实际字节数除以十亿，不是运行内存。

仅用于受信环境和授权的非敏感材料。没有账户认证或内置 TLS；会话标识存在标签页 sessionStorage，勿分享、复制标签页或导出敏感结果。服务器只接受本会话索引 ID，按会话独立落盘，最多 64 个会话、各 4 个索引、8 条历史任务。闲置两小时后在下一次会话访问时回收，重启后不可复用，异常退出可能遗留临时目录。不要将工作区指向任何真实资料库。原 `/ask` 仍只用内置样例和默认基线。

### 双设备部署与 CLI

先按下文启动 CPU 服务与 B70，确认配置中的 OVMS 使用 `127.0.0.1` 和显式端口。核对 PCI、render 节点和设备全名后，在 `../models/uhd/` 下分别放置 `embedding/query/rerank/whisper/det/rec` 六份同名独立模型副本，不能与基线共用可写图目录。下列每个服务单独前台运行，使用已核实的核显节点：

```bash
export RENDER_NODE=/dev/dri/by-path/pci-0000:00:02.0-render
bash deploy.sh doc ../models/uhd/embedding 39221 UHD770
bash deploy.sh query ../models/uhd/query 39222 UHD770
bash deploy.sh rerank ../models/uhd/rerank 39223 UHD770
bash deploy.sh asr ../models/uhd/whisper 39224 UHD770
bash deploy.sh det ../models/uhd/det 39225 UHD770
bash deploy.sh rec ../models/uhd/rec 39226 UHD770
```

用 `docker inspect` 确认核显容器只映射核显节点、图目标为 GPU。`--weights` 仅用于已核实的 P1 模型布局和本版精度；`--uhd-port-offset 100` 启用启动时 XML/BIN 比对、就绪和模型 ID 检查，缺失组合不可选，变更部署后重启工作台。索引加载检查模型、向量数与查询维度。以下监控命令的两个设备 ID 先用 `xpu-smi` 核对；面板按样本 PCI 地址区分本机 UHD 与 B70，不按序号猜测。

```bash
python monitor.py --interval 200 --gpu 0 --gpu 1 --output ../private/host.jsonl
python web.py --mode external --port 8837 --weights ../models --uhd-port-offset 100 --max-concurrency 4 --workspaces ../private/workspaces --samples ../private/host.jsonl --report ../reports/report.html
python campus.py build --mode external --docs samples/office --weights ../models --uhd doc
python campus.py ask --mode external --calendar samples/office.json --text "2030-04-08 项目评审需要什么？" --requests 4 --concurrency 2 --weights ../models --uhd query_embedding rerank
```

CLI 不加 `--uhd` 即使用原配置。实时面板每秒批量读取最近 30 秒的原始点，CPU 目标 200 ms，GPU 独立约 1 秒；顶栏对齐所选请求。物理核利用率为 SMT 线程平均，核显共享内存值来自驱动，不等于独占显存。IMC 权限不足、驱动未提供带宽或断流均显示 N/A，不自动调整系统权限。历史报告是独立文件，不随当前路由变化。

## 离线演示（纯标准库，不代表模型性能）

```sh
python campus.py build --mode demo
python campus.py ask --mode demo --text "2030-04-08 有什么课，要准备什么？"
python campus.py ask --mode demo --requests 8 --concurrency 2
python -m unittest
```

所有样例均为虚构。预期看到 14:00 星舟实验课、蓝色记录本和护目镜，以及日程和文档引用。
demo 只做日期匹配（缺省 2030-04-08）、字符二元组余弦检索、重合度排序和摘录，不调用网络、FAISS 或语音模型。

## Core OVMS 和 B70 vLLM

Linux Docker 部署，每条命令分别在一个终端前台运行，只发布回环地址。**使用可写的独立 IR 副本**：OVMS 会在模型目录写入图配置，文档和查询各一份。采用 `openvino/model_server:2026.5.0-gpu`，CPU 模式不传任何显卡。端口示例：

```sh
bash deploy.sh doc ../models/embedding 39121 CPU
bash deploy.sh query ../models/query 39122 CPU
bash deploy.sh rerank ../models/rerank 39123 CPU
bash deploy.sh asr ../models/whisper 39124 CPU
bash deploy.sh det ../models/det 39125 CPU
bash deploy.sh rec ../models/rec 39126 CPU
```

- 文档与查询：同一 BGE-large-zh-v1.5 IR，包括 tokenizer、config 和模型，CLS、归一化。`/v3/embeddings`。
- 精排：`/v3/rerank`。默认 `bge-reranker-large`；使用 `RERANK_MODEL=bge-reranker-base` 或 `bge-reranker-v2-m3` 时须同时换对应 IR 和客户端模型名，不会自动替换。原生 GenAI 与 OVMS 的数据不可合并。
- ASR：`/v3/audio/transcriptions`，传 `model,file`，返回 `text`。可从已授权 Whisper large v3 turbo 权重用 `optimum-cli export openvino -m "$WHISPER" --task automatic-speech-recognition-with-past --weight-format fp16 ../models/whisper` 导出。
- OCR：安装 `requirements-ocr.txt`，模型目录含 `1/model.xml` 和 `.bin`。在 `[ocr]` 填写 `det` 和 `rec` 完整 URL（路径分别为 `/v2/models/ppocrv5_det/infer`、`/v2/models/ppocrv5_rec/infer`），`charset` 指向识别模型对应的 `inference.yml`。适配 PP-OCRv5 mobile FP32 KServe 二进制接口，输入 `x`，输出 `fetch_name_0`，检测 960×736、识别 48×320、批量 1。客户端执行水平框裁剪与 CTC 解码，非复杂版面解析器。
- 核显方案：先在宿主机用 `lspci -nn`、`ls -l /dev/dri/by-path` 确认实际 PCI 和设备名。设置 `RENDER_NODE` 为对应完整 render 路径，将 doc 和 rerank 最后一个参数改为 `UHD770`。只映射该节点，设备不匹配时拒绝启动，不能把只暴露 B70 的 `GPU` 当核显。Core 大模型可用 `CORE_MODEL=模型名 bash deploy.sh core-llm 模型目录 端口 CPU` 生成 OVMS text_generation 图。

**B70**：先确认空闲显存和磁盘，设置 `RENDER_NODE` 为 B70 对应的 PCI render 路径。2026-12-24 从 Docker Hub 解析的正式版本为 `vllm/vllm-openai-xpu:v0.35.0`，当日 `latest` 和该版本的 digest 均为 `sha256:93ce21e9347e3087b2292dda4b3e3a64aa9b40a1d2155f658d7c4263ea376e6f`。脚本锁定 digest，不跟随 nightly。权重只读挂载，须另行准备。两条命令二选一：

```sh
# 单独的 35B-A3B AWQ INT4 g32 联调配置，权重以 compressed-tensors 封装
bash deploy.sh b70-35 ../models/Qwen3.6-35B-A3B-AWQ 39127
# 最终目标 27B AWQ INT4，非上面的模型
bash deploy.sh b70 ../models/Qwen3.6-27B-AWQ 39127
```

`[llm]` 使用 `/v1/chat/completions`，`model` 必须与实际服务相同（35B 为 `Qwen3.6-35B-A3B-AWQ`，27B 为 `Qwen3.6-27B-AWQ`），无自动回退。选择 CPU 基线时同步修改配置中的设备标签。

## CLI

建议使用 Python 3.12 虚拟环境。安装 `python -m pip install -r requirements.txt`，
复制 `p1.example.toml` 为 `p1.local.toml`，填写经授权的完整 POST URL 和服务实际模型名。
设备字段仅记录部署目标，不负责绑定硬件。可选 Bearer 令牌只通过环境变量
`P1_DOC_KEY`、`P1_QUERY_KEY`、`P1_RERANK_KEY`、`P1_LLM_KEY`、`P1_ASR_KEY` 提供。

```sh
python campus.py build --mode extract --docs samples/office
python campus.py ask --mode extract --calendar samples/office.json --text "2030-04-08 项目评审需要准备什么？"
python campus.py build --mode external --docs samples/office
python campus.py ask --mode external --calendar samples/office.json --text "2030-04-08 项目评审需要准备什么？" --requests 4 --concurrency 2
python campus.py ask --mode external --calendar samples/office.json --audio question.wav
python campus.py ask --mode external --calendar samples/office.json --ocr question.png
```

1. 递归读取 UTF-8（含 BOM）TXT、MD、Markdown。首层目录为类别；扁平文件支持 `类别_YYYY-MM-DD_标题`，否则为 default。日期取文件名首个 YYYY-MM-DD，否则取本地修改日期。保留相对来源和块号。按空行分段，长段每块 400 字符、重叠 40。每批最多 8 块送文档端点，归一化并持久化为 FAISS IndexFlatIP。
2. 文本、语音、图片三选一。真实模式须显式指定日程 JSON 数组（见 `samples/office.json`），无日程使用空数组，不要使用合成课程代替办公日程。
3. external 首次规划必须仅返回 `{"tool":"calendar","date":"2030-04-08"}` 格式。客户端只按日期读取一次本地日程，不执行任意工具。第二次生成检索词。extract 仅识别显式日期，否则按本地当天查询。
4. 查询前缀只添加一次。召回最多 10 块，精排取最多 3 块交给第三次 LLM 回答。客户端校验引用编号并补充来源，不验证事实。

## 计时与数据边界

`--requests` 为同一输入的总请求数，`--concurrency` 为同时在途上限。建库打印总毫秒；
问答逐请求输出各阶段和 total（毫秒，含网络，排除排队、加载索引和打印），
追加到 `.local/<模式>/timings.jsonl`，只记录随机 ID、模式、相对起点、耗时、成功状态和错误类型。`timeline.html` 为最近一批时间轴。失败请求不取消其他请求，批次有失败返回非零。吞吐为成功数除以批次墙钟时间，p50/p95/p99 仅统计成功请求，采用最近秩。`stream=true` 时 `ttft` 为最终 LLM 请求开始到首个非空正文增量的时间，已包含在回答耗时内；收到完整 SSE 后再校验和显示引用。

`--store` 可替换 `.local`。仅加载可信本地索引；清单包含原文和来源，旧 FAISS 文件在重建后保留。
不要同时对同一目录建库，语料或模型改变后重建。终端可能显示原文和文件名。
外部模式会发送文档、问题、日程或音频到配置的服务，仅在获授权后使用。真实数据、服务配置、凭据、输出、索引及日志均应留在版本库外，不要覆盖受跟踪的合成样例。

## P1 主机监控和固定案例报告

先在 Linux 宿主机选择能够读取 `uncore_imc_free_running_*` 计数器的 `perf`，设置环境变量 `PERF` 为其可执行文件路径。不要改系统权限。运行对照时先停止常驻采集器，依次执行：

```sh
umask 077
python compare.py --mode extract --samples 12 --store ../private/retrieval --perf "$PERF"
python compare.py --mode external --samples 8 --store ../private/full --perf "$PERF"
python report.py ../private/retrieval ../private/full --output ../reports/report.html
```

每个目录必须是新目录。固定办公样例和问题，先预热两次，再按关闭、200 ms、1 s 三档各跑并发 1、2、4。程序保留逐请求阶段的本机 Unix 毫秒时间戳、实际耗时、资源 JSONL、批次统计和回答。`report.py` 生成此次 P1 配置的中文自包含 HTML，含固定实验背景说明，仅用于该配置；移植到其他设备前须更新说明。不要把非合成输入或不可信日志传给报告生成器。

常驻采集和页面分别在两个终端运行：

```sh
python monitor.py --perf "$PERF" --interval 200 --gpu 0 --output ../private/host.jsonl
python web.py --mode external --port 8837 --report ../reports/report.html --samples ../private/host.jsonl
```

`/report` 在线查看，`/download` 下载同一文件。`/samples` 只返回最近 30 秒的主机指标；请只指定本项目采集器生成的专用文件。原始点在磁盘追加保存，长期运行请监控空间并定期归档。页面每秒刷新，将最近一次请求与同机时间戳对齐。不跨机器比较绝对时钟。

Linux `/proc/stat` 差分计算逻辑线程占用，SMT 兄弟平均为物理核百分比，再按物理核计算 P/E 组均值。频率为 `scaling_cur_freq` 读数，不是标称频率。已用内存按 `MemTotal - MemAvailable`，IMC 由 perf 实际间隔换算，单位为十进制 GB、GB/s。重复 `--gpu` 可指定多个 XPU ID；每个设备通过 `xpu-smi stats -j` 约每秒独立采一次，保留工具观测窗口与采集间隔。未提供的计数器为 N/A，不用理论带宽替换。
