# 日程与会议助手 Phase 1 · Case 1

独立的 Python 3.11+ asyncio 客户端，不依赖 EC-RAG。从项目根目录运行。

**独立预设对照报告**：使用同一批合成会议样例的 `CPU` 和 `UHD770` 两组工作台导出，每组包含 `-build.json`（一次示例建库）及 `-1.json`、`-2.json`、`-4.json`（使用本组索引，每组预热 1 次、正式 8 次，固定问题「2030-04-08 项目评审需要准备什么？」）。运行 `python presets.py render EXPORT_DIR presets.html` 离线生成，再用 `python presets.py serve presets.html` 在本机 8839 端口查看 `/report`、下载 `/download`。只接受完整成功批次，问题和生成设置须由采集者确认；不读取服务配置、不触发推理。原始导出与 HTML 均不进 Git。

| 模式 | 检索 | 规划、检索词、回答 |
|---|---|---|
| `demo` | 标准库字符匹配 | 规则，非模型成绩 |
| `extract` | OVMS BGE + FAISS + OVMS 重排 | 日期规则、日程标题、原文摘录，无 LLM |
| `external` | 同上 | 三次真实模型调用，最后一次可用 SSE |

运行 `python web.py`，打开 `http://127.0.0.1:8836/`。默认 demo 为离线规则模拟，不能作为真实性能。`--mode extract` 使用真实检索和规则摘录；`--mode external` 使用完整在线链路。只读日程及可选建库样例均为合成资料。页面不能指定服务器路径，不写问答日志，启动时不自动建库。

### 工作台操作

**离线与在线流程图**：两条箭头链按后端阶段开始、结束、失败和跳过状态刷新。文本入口跳过语音；复用已加载索引时不重复计算建库。OCR 为包含检测和识别的总阶段，首字包含在回答中。短于轮询周期的步骤可直接显示完成。单独建库或问答不会伪造另一条链的执行。

**① 模型编排**：点任意模型行后，在详情核对设备、角色和 URL。启动只加载模型。单服务预热做一次固定合成推理，结果绑定该实例 15 分钟，不替代整链路预热。快测为 3 次，定时基准可选单路延迟或并发吞吐（1–4，受服务上限约束），时长 `duration_s` 默认为 60 秒，可选 1–300 整秒。单测自带独立的合成预热样本，不计入成绩，不启动服务。并发表示客户端在途请求，原生模型子进程串行推理。客户端耗时包括传输和等待，内部推理时间仅在服务提供时显示，启动、冷加载另列。计时从预热完成开始，达到设定时长或收到停止请求后不再补发，等待在途请求结束。尾时为实际测量窗口超出设定时长的部分。P50/P95 取成功请求最近秩，吞吐分母包括失败等待和尾时。导出包含配置、实测窗口、尾时和请求明细。结果卡片按模型类型给指标：大模型看 TTFT、TPOT、输出 tokens/s；语音看实时率 RTF 和实时倍数；Embedding 看 texts/s 或 chunks/s；Rerank 看 pairs/s 和单对耗时；检测看 pages/s；识别看 lines/s；图文匹配看 pairs/s。页面顶部的平台资源条由 `resources.py` 读取本机 CPU、内存、核显/独显、NPU、磁盘和系统版本。

**② 节点配置**：在 Offline / Online 两张图选择就绪的服务，Tab 聚焦后按 Enter / 空格打开侧栏，Esc 关闭并返回节点。模型与引擎选择即时写入草稿，固定工具只显示说明。预设与当前组合不一致时标记「自定义」。运行和历史结果只读；可返回原草稿，或「复制配置到草稿」后修改。复制仅保留路由，不复制旧耗时。跳过或复用的节点显示配置，不代表本次执行过推理。

**实时负载**：四条折线共用最近 30 秒时轴，悬停对齐原始点与阶段轨。实时接口按物理核求和：每个 P 核先平均其 SMT 线程，再分别合计 P 和 E。每核 100%，上限随物理核数变化；i7-13700 的 P、E 各为 0–800%，两块 GPU 各为 0–100%。带 NPU 的平台多一组 NPU 利用率（驱动忙碌时间占比）与占用内存；没有 NPU 时该组不显示。缺任一物理核样本时该组留空。原始日志与历史报告仍保留原组均值。内存卡区分系统、共享核显与独立显存。展开可看频率、实际采样间隔、带宽、逐核明细与 N/A 原因。整个面板可点“收起”折成右侧窄栏、把宽度让给页面，再点“展开实时负载”恢复，状态记在本浏览器。

**模型编排**：按硬件分块（CPU、核显、NPU、各张独显、远端），每块一行一个模型，行内是精度、框架、参数量、权重、占用内存和状态、启动 / 停止按钮。一个「模型 × 精度 × 框架 × 设备」就是一个服务。用各块右上角的下拉框添加模型，添加不会启动；正在运行的模型一定显示，只有已停止的行能从设备框移除。当前设备框里的模型可以存为「组合」：点组合只载入、不启停任何模型，之后可继续增删（标「已修改」，可更新本组合或另存）；「启动本组合」逐个启动设备框里未运行的模型（大模型最后），从不停止组合外的模型，它们标「组合外」。部署在引擎上的模型都显示在设备框里，OCR 模型也一样（运行中的全部显示，停止的只显示当前 OCR 配置用到的），但它们只显示、可点开测速，选择、启停和选卡只在 01 的“OCR 配置”里做；OCR 模型不随组合启动或保存。设备框内容和组合按平台保存在 `private/boards.json`（`boards.py`），所有访问者共享。点一行查看 URL、预热、快测和定时基准。**01 只管部署，02 选用，03 只显示状态**：在 02 链路图上点模型节点，从 01 设备框里能做该环节的服务中选一个（例如离线文本向量选核显、在线查询向量选 CPU）。选择按浏览器保存；没选过或所选服务已从设备框移除时自动改选一个（在线优先，其次按 B70、核显、NPU、CPU）；所选服务只是停止时不改。查询向量要与资料库建库时的文本向量同模型、同精度。OCR 仍在 01 的 OCR 配置里选，02 的检测、识别节点只显示。BGE-large 的文档与查询编码在同设备共用一个端点。Core 13700+1xB70 另有一组由独立 OVMS 容器提供的服务（`ovms_extra.py`，端口 39401 起）：Whisper、bge-reranker-base、PP-OCRv5 mobile / server 的 INT8，SigLIP2（FP16、INT8；CPU、核显、NPU）和 Qwen3-VL 向量、重排（INT8；CPU、核显）也有 OVMS 版，图文完整：各静态图在一个容器里按经典模型托管（KServe 二进制张量），分词、图片预处理和拼接仍用 `extra_models.py` 在页面服务里做；核显上的 Qwen3-VL 图用 `EXECUTION_MODE_HINT=ACCURACY`（默认设置下向量和分数出错，OVMS 2026.5.0，Arrow Lake）。Qwen3-VL 不提供 OVMS NPU 版：语言图在 270K 的 NPU 上能编译但执行报 `ZE_RESULT_ERROR_UNINITIALIZED`，Runtime 版同样如此。只有 `<weights>/ovms/` 下准备好的模型才会出现，用 `python ovms_extra.py --weights … --extra-root … --ir-root …` 生成（硬链接，不复制权重）。

**启停**：打开页面即可启停，停止和应用配置前要求确认。页面没有账户认证：能打开工作台的人都可以停掉任一模型（包括 B70 大模型），仅限受信内网。

「测速 / Test」只调用该行模型，不使用上传资料。服务检查和原生子进程冷加载单列；预热 1 次后测量 3 次，P50/P95 取热样本最近秩，吞吐按热样本合计工作量除以合计调用时长（含本机传输），不含冷加载。LLM 单测均用独立流式提示，TTFT 为热样本平均，TPS 包括首字等待。OCR 用固定张量，ASR 使用部署方专备 `synthetic.wav`（16 kHz、单声道、43,208 帧）；这些是功能短测，不是基准报告。修改选择会清空行内旧结果，历史记录仍保留当时的模型与设备。

**模型发现**：在下文 `web.py` 命令追加 `--ir-root "$IR_ROOT" --hf-root "$HF_ROOT" --vl-root "$VL_ROOT"`，三个参数仅由管理员指定。清单合并受信配置中的服务、BGE IR、原始 HF 和 Qwen3-VL 权重；「刷新」重新读取，不扫描端口或展示目录。原始 HF、VL 子图仅列原因。BGE IR 目录布局为 `<IR_ROOT>/{bge-large-zh-v1.5,bge-reranker-base,bge-reranker-large}/{fp16,int8}/`，需完整模型与 tokenizer XML/BIN、config.json 和本地 `openvino-genai`（P1 使用 2026.5.1）。OpenVINO Runtime 适配 PP-OCRv5 检测和识别，读取 `--weights` 下 `{det,rec}/1/model.xml` 及对应 `.bin`。仅放置已核实的权重，禁止符号链接。相同型号、精度和设备的原生文档与查询编码共用一个常驻 Linux 子进程，原生精排逐对处理。服务预热、单测、链路和正式任务都使用同一个已加载实例。

**③ 链路测试与预热 → ④ 独立执行**

1. 在图上方选「外围模型用 CPU」或「外围模型用 UHD 770」。两者均使用 OVMS，规划、检索词与最终回答共用 B70 vLLM，工具和 FAISS 使用 CPU。离线图共六步：文件解析 → 图文识别 → 分块 → 文本向量 → 向量索引 → 持久化。点击 OCR，在同一侧栏切换检测（det）和识别（rec），分别选择已部署的模型与精度、引擎与设备，可混用 CPU 和核显。只有 OpenCV 预处理与拼接固定在 CPU。快测、定时延迟或吞吐基准只针对当前子模型，结果按任务保存在历史中。文档编码、ASR、查询编码和重排仍可单独修改。保存与恢复只在本浏览器存模型路由。每次提交冻结配置，服务失败不会换设备重试。
2. 空会话先选择离线样例，点击「链路预热」，再点「执行建库」。只读预检不执行推理；试跑可选。新建成功会选中兼容索引，此时再做在线预热和正式问答。若查询模型、精度不同，需手工切换到兼容编码器或重建。离线试跑与预热只处理固定样例或合成图片，完成解析、按需 OCR、分块、编码、建索引、落盘和读回，临时索引随即删除。正式输入也支持授权的 UTF-8 TXT/MD、PDF、PNG、JPEG，每次 1–4 文件、合计 ≤4 MiB、≤12 页、8 万字、256 块。PDF 在预览时按可能需要 OCR 准备，正式执行先取文本层，仅空页和图片调用识别。PDF 需 Linux `poppler-utils` 和 `prlimit`。
3. 在线明确选一个已建索引，查询模型与建库模型和精度必须一致。选择问答或基准测试、文字或单声道 16 kHz PCM16 WAV（≤30 秒）。在线测试与预热使用合成问题或合成音频，读取所选会话索引，执行全链路检索和回答，不保留预热答案；不会自动建库或回退。测试不会签发执行资格。正式任务必须另点执行。
4. 准备有效 15 分钟，路由、任务类型、模态、索引、服务实例或模型变化须重新准备。基准并发 1/2/4（受 `--max-concurrency` 限制），请求 1–24。离线只计总耗时、pages/s、chunks/s 和阶段。在线吞吐为成功请求数除以测量窗口秒数，P50/P95 为成功延迟最近秩；服务预热、链路测试及链路预热均不计入。离线、在线、单测分别筛选历史及下载相应 JSON。历史 8839 对照报告继续使用原始存档的导出。
5. 流程约每 350 ms 读取后端状态，短步骤可能直接显示完成。LLM 吞吐为服务报告的输出 token 数除以该阶段总秒数，不是纯解码速率；缺 usage 不估算。首字为第一个非空内容增量，包含在回答内。检测/识别分别累计 HTTP 推理调用时间，包含在 OCR 总耗时内。BGE 参数量按对应原始权重元素计，35B/A3B 为标称量；GB 按部署模型二进制实际字节数除以十亿，不是运行内存。

仅用于受信环境和授权的非敏感材料。没有账户认证或内置 TLS；会话标识存在标签页 sessionStorage，勿分享、复制标签页或导出敏感结果。服务器只接受本会话索引 ID，按会话独立落盘，最多 64 个会话、各 4 个索引；离线、在线、单测各保留 8 条历史。闲置两小时后在下一次会话访问时回收，重启后不可复用，异常退出可能遗留临时目录。不要将工作区指向任何真实资料库。旧 `/ask` 和整链路入口已移除。

### 启停权限与容器代理

Web 进程不直接操作 Docker。由获授权的主机操作者启动容器代理，Web 通过 `--broker-socket` 指向同一私有 socket。代理只控制本项目的 11 个容器（`deploy.sh` 的名称和端口：CPU 39121、39123–39126，UHD 770 39221、39223–39226，B70 39127）。运行中的容器，名称、镜像、命令行、端口、模型挂载和设备全部一致才认作本项目容器，因此 `deploy.sh` 启动的实例可直接停止，代理重启后仍可控制；同名但不一致的运行中容器显示“故障”且不接管。带本项目标签的未运行容器（已退出或仅创建，如机器重启后）一律显示“已停止”，不比较其配置和设备编号；点“启动”（含启动本组合、全部启动）先删除它，再按当前设备和设置新建，从不复用。没有本项目标签的同名未运行容器不接管、不删除。容器不设自动重启。页面不接收镜像、路径、端口或设备节点。

```bash
SOCK="$(realpath ../private)/campus-managed.sock"
../.venv/bin/python container_broker.py --socket "$SOCK" --weights "$(realpath ../models)" --allow-b70
../.venv/bin/python web.py --mode external --config p1.local.toml --weights ../models --uhd-port-offset 100 \
  --broker-socket "$SOCK"
```

不加 `--allow-b70` 时 B70 只能停止、不能启动。启动 B70 前代理确认没有其他运行中的容器占用该显卡。启动请求立即返回，页面显示「加载中」直到模型就绪；大模型需数分钟。容器退出显示「故障」，可再次启动或停止清理。同一时间只执行一个启停操作，任务、测试和预热期间拒绝启停。`--prefix case1test --port-offset 1000` 用于隔离验证启停，不触碰正式容器。

原生 OpenVINO 服务由 Web 进程托管，启停方式相同；空闲约 30 分钟后释放。SSH 操作者入口（`--operator-socket`，仅 Linux，同 UID）保留：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18837:/path/to/private/campus-operator.sock intel@P1
```

| 选项 | 限制与生效范围 |
|---|---|
| CPU | 系统自动、物理核总数、P/E 分配；同核心的 SMT 线程一起选择。应用会重启该服务。 |
| B70 vLLM | 显存比例 0.50–0.90，上下文 2048/4096/8192，并行序列 1–4。应用会重启该服务。 |
| MTP | 此部署未验证，固定关闭，服务端拒绝开启。 |

### 双设备部署与 CLI

先按下文启动 CPU 服务与 B70，确认配置中的 OVMS 使用 `127.0.0.1` 和显式端口。核对 PCI、render 节点和设备全名后，在 `../models/uhd/` 下分别放置 `embedding/query/rerank/whisper/det/rec` 同名独立模型副本，不能与基线共用可写图目录。下列每个服务单独前台运行，使用已核实的核显节点：

```bash
export RENDER_NODE=/dev/dri/by-path/pci-0000:00:02.0-render
bash deploy.sh doc ../models/uhd/embedding 39221 UHD770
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

### 流水线图（React Flow）

02 的建库图和在线图用 React Flow（@xyflow/react 12）画：卡片仍由 `workbench.js` 生成并原地更新，`ui/chart.jsx` 只排版、连线，节点不能拖动，不占用滚轮和触摸滑动。构建产物 `chart.js`、`chart.css` 直接提交，部署机不需要 node，也不访问 CDN；页面按内容哈希引用，浏览器长期缓存，传输时 gzip。改了 `ui/chart.jsx` 后执行 `cd ui && npm ci && npm run build`，并一起提交产物。

建库图默认按输入类型拆分：TXT/MD、Image（仅多模态）、PDF 各一行，解析、向量、索引、持久化等共用环节在每行各画一次；上下叠放的两张小卡只留要点，完整文字在悬停提示和点开的详情里。取消勾选“拆分显示”回到合并图，选择按浏览器保存。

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
bash deploy.sh rerank ../models/rerank 39123 CPU
bash deploy.sh asr ../models/whisper 39124 CPU
bash deploy.sh det ../models/det 39125 CPU
bash deploy.sh rec ../models/rec 39126 CPU
```

- 文档与查询：同一 BGE-large-zh-v1.5 IR，CLS、归一化，`/v3/embeddings`。两者共用文档端点；`query/` 目录仍保留，用于核对两份权重一致，`[query].url` 填文档端口加 1，无需启动服务。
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

`/report` 在线查看，`/download` 下载同一文件。`/samples` 只返回最近 30 秒的主机指标；请只指定本项目采集器生成的专用文件。原始点在磁盘追加保存，长期运行请监控空间并定期归档。页面每秒刷新，将最近一次请求与同机时间戳对齐；页面自己保留 30 秒窗口，用 `/samples?since=<ts>` 只取新点（超出 30 秒或服务端时钟回退时返回全量）。单次请求失败或超时不清屏，下一次改为取全量（全量请求超时 20 秒，增量 3.5 秒），最新点超过 3.5 秒才显示“断流”。不跨机器比较绝对时钟。

Linux `/proc/stat` 差分计算逻辑线程占用，SMT 兄弟平均为物理核百分比，再按物理核计算 P/E 组均值。频率为 `scaling_cur_freq` 读数，不是标称频率。已用内存按 `MemTotal - MemAvailable`，IMC 由 perf 实际间隔换算，单位为十进制 GB、GB/s。重复 `--gpu` 可指定多个 XPU ID；每个设备通过 `xpu-smi stats -j` 约每秒独立采一次，保留工具观测窗口与采集间隔。未提供的计数器为 N/A，不用理论带宽替换。

## 建库与检索（资料库）

页面“资料库 / Dataset library”把测试机上的目录建成可检索的库。目录只能是 `<根目录>/datasets/` 下的子目录（用 scp/rsync 复制进去；平台缺少 P1 上的某个子目录时，hub 更新会从 P1 补齐，不覆盖已有的；P1 不可达、P1 也没有或目标盘空间不足时只提示并跳过，不中断更新）或仓库自带的 `samples/library/`。建库按所选的流水线处理文件（见下表）。文字可同时检索两个索引，图片可检索图像索引。所有模型（OCR、文本向量、查询向量、重排、图像向量、多模态向量 / 重排）都先在 01 部署并启动，在 02 选用（OCR 在 01 的 OCR 配置选）；03 建库和检索只显示所选模型的状态，不能在 03 改。建库流水线在 02 的“建库流水线”选择，02 画出的卡片随之变化。

页面上只有这一处建库。流水线有三种：

| 流水线 | 读什么 | OCR | 建库模型 | 检索 |
|---|---|---|---|---|
| 纯文本 | 只读 TXT / MD；PDF 和图片跳过 | 无 | 文本向量 | 召回 10 条后用文本重排排序 |
| 文本 PDF | TXT / MD + PDF 中的文字（含扫描页）；图片跳过，不提取插图 | PP-OCRv5（官方或本项目实现） | 文本向量 | 同上 |
| 多模态 | 全部类型 | PaddleOCR-VL（官方或 OpenVINO 优化流程）识别 PDF 页面；图片文件和插图不做 OCR | 文字和所有图片用 Qwen3-VL-Embedding-2B 进同一向量空间，图片另用 SigLIP2 | 文字查询召回文本和图片后由 Qwen3-VL-Reranker-2B 重排成一个列表；以图搜图走 Qwen3-VL 和 SigLIP2 两路召回、合并后重排 |

多模态流水线按文件类型分支：文本用 Qwen3-VL-Embedding；图片文件用 Qwen3-VL-Embedding 和 SigLIP2；PDF 每页先过 PaddleOCR-VL，文字、图片和图表进 Qwen3-VL-Embedding，图片和图表再进 SigLIP2。PDF 的图片和图表只取版面分析框出的区域（扫描页也一样，整页不进图像索引，也不抽取 PDF 内嵌位图）；服务没返回版面信息时只记告警。文本 PDF 流水线不取插图。这两种流水线建库时所选 OCR 必须在线，即使目录里没有 PDF；建库记录的 `ocr_used` 按本次是否实际调用过 OCR 记录。检索：文搜文、文搜图用 Qwen3-VL-Embedding 召回、Qwen3-VL-Reranker 重排；以图搜图由 Qwen3-VL-Embedding 和 SigLIP2 两路召回后重排；所需服务缺一个、离线或与索引的模型不同，检索直接报错，不返回部分结果。02 的建库图从左到右：文件解析分流后是 TXT/MD（分块）、图片、PDF（渲染 → 版面分析 → 识别；文字分块，图片和图表裁剪）三个入口，多模态时分三行：文本与多模态向量在上，图片与图像向量（SigLIP2）居中，PDF 链在下，其文字和裁剪出的图向上接入两个向量节点；向量模型和向量索引各一个节点；放不下时横向滚动；本次没有的类型标“本次无此类文件”。建库时节点按与在线链路相同的样式高亮（运行、完成、失败）。没有任何本流水线可读的文件时给出提示，不写索引，原有资料库保持不变。旧版“文本型”“轻量多模态”建的库在资料库下拉框和流水线名称后标“（旧）”，仍可检索和问答，不自动迁移；这两种流水线的已存配置只能删除。两个 Qwen3-VL 模型优先用 B70 上的 vLLM 服务（目录 `<weights>/vllm/Qwen3-VL-{Embedding,Reranker}-2B`，实测两者合计约 16 GB 显存）；也可用 CPU、核显、B70 或 NPU 上的 OpenVINO Runtime 服务 `vl_embedding` / `vl_rerank`（INT8，需要图像部分，见下文“其他模型”），具体用哪个在 02 选。只含文本部分的模型目录不再列出。Runtime 版的图片固定缩放并补白到 640×480；以图搜图重排时把图模型扩到两张图的长度（首次以图搜图时编译一次，多占一份图模型内存）。两者都没有的机器上该选项置灰。在线问答选多模态资料库时，查询向量和重排换成这两个 Qwen3-VL 模型，大模型只拿文字证据、不看图片；在此之前建的多模态资料库需重建才会出现。单张 B70 上两个 Qwen3-VL 模型占约 16 GB，Qwen3.6-35B（权重 23 GB）放不下，在线问答用 B-Line Qwen4，实测三者共约 32.5 GB）。资料库记住自己的流水线，检索按它执行。“＋ 保存当前配置”把模型、设备和流水线设置存成 chip（`private/library-presets.json`，所有访问者共用），点击即恢复，chip 上显示该配置最近一次完整建库的耗时。流水线可选串行（一个文件做完再做下一个）或并行（多个文件同时处理，解析+OCR、文本编码、图像编码各自限并发，同一文件的文本和图片同时编码）。建好的资料库可在“在线问答”的“兼容索引”中选择（用文本索引，模型跟随资料库的流水线）。默认每个文件都走完整流水线，勾选“沿用缓存”才只处理新增和改动的文件；各阶段耗时显示在卡片中，并追加到 `private/library-runs.jsonl`。“清库”删除全部资料库，原始文件和建库记录保留。资料库按“代”保存（`<名称>/gens/`，`CURRENT` 指向已发布的一代，`library_store.py`）：建库全部写盘后才切换，重建时旧版一直可检索；取消或失败时已完成的文件留作断点（`PENDING`，勾选“沿用缓存”续建，超过 7 天在服务启动时清除）；正被读取的资料库不能删除。旧布局的资料库可直接检索，下次建库时迁移。这些协调都在内存里，页面服务须是单进程。当前为串行处理；不支持的格式（docx、pptx、xlsx 等）会跳过并列出。

分块默认把同页短段落合并到一块，每块最多 450 字、相邻重叠 50 字（可改，100–500 字，重叠不超过一半；页面按所选模型标明输入上限：向量模型单块 512 token，重排模型问题与文本块合计 512 token），也可选“按空行分段，不合并”。PDF 有两种读法可选（默认全部 OCR）：“优先读文字层”（有文字层的页直接抽取，扫描页做 OCR）和“全部页面做 OCR”（不读文字层，每页渲染成图后整页识别；用于评测 OCR 链路）。整页识别时检测保持页面比例，长行在空白处切段后逐段识别。在 P1 上对 40 页样本与文字层对照，字符召回 99% 以上。

OCR 的部署、实现和设备在 01 模型编排顶部的“OCR 配置”里选择，02 和 03 自动跟随；“PDF 处理”（读文字层或全部页面做 OCR）也在那里选，只有 PP-OCRv5 · 本项目流程能读文字层，其他实现锁定为全部页面做 OCR，03 只读显示；那里按步骤逐行列出本配置用到的模型服务（状态、启停、全部启动 / 全部停止，点一行在下方测速）。“全部启动 / 全部停止”旁的“联动启停”开关用于拆分部署（默认开启，记在本浏览器）：开启时各行没有启动 / 停止按钮，只能一起启停，“全部启动”只启动还没在线的服务（VL 拆分先识别模型、后版面），选设备和选卡仍逐行操作；关闭后每一行可单独启停。整条部署只有一行，不显示开关；“添加模型”下拉框不列 OCR 模型。OCR 模型只在“OCR 配置”里启动和停止；设备框里的 OCR 行只显示状态。点这一行的状态按钮（未启动、在线、加载中、故障等），“OCR 配置”会切换到这个服务对应的实现方式、部署方式和这一步的模型、精度、框架、设备、卡号（其他步骤保持原选择），并滚动到对应行闪烁提示；目标与当前配置相同时只定位。切换后顶部提示“已切换到 …（原为 …）· 恢复”，点“恢复”回到第一次跳转前的完整配置（含 PDF 处理）；在 OCR 配置里启停或切换联动不影响“恢复”，手动改任意一项、套用已保存配置、开始链路预热或建库、刷新页面后它失效。整条部署有一个“OCR 设备”下拉；拆分部署时每一步在自己行里单独选设备（官方 PP-OCRv5 的 5 步、VL 官方的识别模型），本项目的检测、识别还可选模型、精度和框架。多卡机器上表中多一列“卡”：放在 B70 上的每个模型各自选启动在哪张卡（默认卡 0，按服务记在本浏览器），运行中的不能改（换卡先停止），状态显示“在线 · B70 #N”。默认值：整条流水线一个服务、官方流程、设备核显优先（没有则 CPU）；设备框默认为 CPU 语音（INT8）和核显文本向量；链路的语音默认用 INT8 服务；测速并发默认 4。PP-OCRv5 有两种实现。**PaddleOCR 官方流程**（默认）：PaddleOCR 3.8.0 通用 OCR 流水线的渲染、前后处理和步骤顺序原样执行（pypdfium2 放大 2 倍 → 文档方向分类 → UVDoc 扭曲矫正 → PP-OCRv5 mobile 检测 → 行方向分类 → 识别），只把推理换成对 5 个模型服务的调用（`std_ocr.py`）；不取 PDF 内嵌插图。**本项目实现**：上一段所述的做法。官方实现需要 `<根目录>/official/venv`（paddlepaddle、paddleocr 3.8.0、paddle2onnx、openvino、httpx、pyyaml）和 `std_models.py <根目录>/models_extra/official_ocr` 生成的模型，再运行 `ovms_extra.py` 建服务目录。NPU 上 UVDoc、检测、识别按官方的动态尺寸无法编译，不提供服务。

### OCR 部署方式

“OCR 部署”下拉按所选实现列出本机支持的方式。**拆分成多个模型服务**：官方 PP-OCRv5 为 5 个 OVMS 模型服务；本项目实现为检测、识别 2 个服务；PaddleOCR-VL 官方流程为版面分析和识别模型 2 个服务。**整条流水线一个服务**：`ocr_std`（官方：页面渲染、5 个模型和前后处理在一个进程内）、`ocr_own`（本项目：检测、识别和前后处理在一个进程内；页面渲染仍在建库程序内）、`ocr_vl:UHD770`（VL 官方，仅核显）或 `ocr_vlov`（VL OpenVINO 优化流程，只有整条）。整条服务没有 NPU 版本。建库配置按步骤记录为 `ocr: {impl, deploy, steps: {步骤: {device, card}}}`（本项目拆分的检测、识别仍记在模型路由里）；旧配置和旧记录读取时自动换算。建库开始前，配置里任一服务未启动会报“OCR 配置中 X 未启动”，不会自动启动。

### 流水线与 OCR

下游不限制上游：01、02 的选项始终可选，02 的流水线不禁用、不隐藏、也不改写 01 的 OCR 设置。01 当前的 OCR 实现不适合 02 的流水线时（多模态要 PaddleOCR-VL，文本 PDF 要 PP-OCRv5），01、02 节点图和 03 模型清单写明缺什么，03 建库按钮不可用；纯文本流水线建库不带 OCR。01 的 OCR 实现也可选“不使用 OCR”：任何流水线下可选并记住，01 不列 OCR 步骤表、设备框不要求 OCR 服务（已在运行的仍列出，可直接停止）；此时 P2/P3 建库缺 OCR、按钮不可用，纯文本建库和问答照常。设备框里的 OCR 状态按钮总是切换 01 到该 OCR，不改 02。本机没有能处理图片的模型时“多模态”仍可选，清单显示缺哪个。仅首次访问时默认流水线取本机能跑的（多模态，否则文本 PDF），01 的 OCR 默认值随之取一次。02 的已保存配置也不改 01 的 PDF 处理，只提示差异。接口同样不代选：多模态建库须在请求里写明向量模型，多模态资料库的问答和基准须写明向量与重排；非本项目 PP-OCR 收到显式的“读文字层”直接报错。

### 优化点说明

页面 02 下方的同名表格与此一致。

| 环节 | OCR 实现 | 做法 | 影响 |
|---|---|---|---|
| 文字识别 | 官方（整条、拆分） | 在识别模型末尾加 TopK(1)：每个时间步只输出概率最高的字（官方解码只用这一个），不再输出约 1.8 万字的整张表。 | 识别结果不变。拆分部署、P1 CPU、9 页：78 s → 13 s。 |
| 模型精度 | 官方 | 权重用 FP32；核显指定 f32 推理。这是还原官方精度，不是加速。 | 核显默认 FP16 时扭曲矫正明显退化（相似度 93.7%，f32 为 99.86%）。 |
| 推理引擎 | 官方 | 推理由 Paddle 换成 OpenVINO，渲染、前后处理和步骤顺序仍是官方代码。 | P1 CPU、9 页，与原生 PaddleOCR 文字相似度平均 99.8%。 |
| OCR 全程 | 本项目 | pdftoppm 渲染；检测固定 736×960、识别固定 48×320；长行在空白处切段；逐行识别；不取插图；模型用 FP16。 | 结果与官方流水线不完全相同。 |
| 分块 | 两种 | 短段落合并默认开启，可改为按空行分段。 | 合并后块数变少，向量化和检索的量随之变化。 |
| 文本向量 | 两种 | 每批 8 块一起请求；精度（FP16 / INT8）在 02 选模型时决定。 | 影响建库耗时。 |
| 建库执行 | 两种 | 并行执行、沿用缓存可选，默认串行、不沿用缓存；预热不计入吞吐。 | 比较性能时保持默认。 |

02 链路编排按建库实际执行的环节列卡片：文件解析、文字层抽取（pdftotext）、页面渲染（pdftoppm）、插图提取（pdfimages）、图文识别、分块、文本向量、图像向量、向量索引、持久化；本次不执行的环节显示为虚线“跳过”。“已存配置”在 02 上方：保存模型、设备、流水线、PDF 读法和并发，可载入、覆盖、改名、删除，所有访问者共用。

建库报告：阶段耗时之外，按文件类型（PDF / 图片 / MD·TXT）给出文件数、页数、OCR 张图、文本块和耗时；资源占用取自主机采样（整机：CPU P/E 核、内存、DRAM 带宽、iGPU / dGPU / NPU，空闲、平均、峰值）。在“建库记录”中勾选两条以上可逐项对比。灯变红的原因记在链路编排上方的“错误记录”里。

## PaddleOCR-VL 1.8

01 的“OCR 实现”里有两个 PaddleOCR-VL 项，属于多模态流水线，03 建库按所选项执行（PDF 每页渲染后整页识别，输出 Markdown 再分块）：

| 实现 | 部署方式与服务 | 版面模型（CPU） | 识别模型 PaddleOCR-VL-1.8-0.9B |
|---|---|---|---|
| PaddleOCR 官方流程（PaddleOCRVL v1.8） | 拆分：`ocr_vl:CPU`（版面与流程）＋识别模型 `B70/vLLM/ocrvl`（有 B70）或 `ocrvl_ov:UHD770`；无 B70 时还可整条 `ocr_vl:UHD770` | PP-DocLayoutV4 | B70：vLLM XPU 0.35.0，FP16，占显存 25%；核显：OpenVINO FP16。没有 CPU 版 |
| OpenVINO 优化流程（[zhaohb/paddleocr_vl_ov](https://github.com/zhaohb/paddleocr_vl_ov)，每批 8 个区域） | 只有整条：`ocr_vlov` | PP-DocLayoutV3（OpenVINO） | 核显或 B70：OpenVINO FP16 |

拆分时 `ocr_vl:CPU` 进程内有一个只监听本机的转发代理，识别请求的地址和并发（vLLM 16、OpenVINO 1）随每个请求带入，所以换识别服务不用重启版面服务；先启动两个服务再建库。原 `ocr_vl:B70` 已退役。两者版面模型不同，识别结果会有差别。带 B70 的机器不提供核显版：它们的 UHD770 跑 VL 流水线会在推理时崩溃。OpenVINO GenAI 尚不支持该模型，模型类来自上述仓库（固定 commit `598857c`）。部署：`<根目录>/private/paddleocr-vl/` 下放 `ov_repo`（该仓库）和 `venv`（CPU 版 torch、paddlepaddle 3.3.1、`paddleocr[doc-parser]==3.8.0`、openvino 2026.5.1、transformers 4.54.0）；`<根目录>/models/paddleocr-vl/` 下放 `base`（OpenVINO IR）、`PP-DocLayoutV4`、`PP-DoclayoutV3-ov`；有 B70 的机器再放 `<根目录>/models/vllm/PaddleOCR-VL-1.8-0.9B`。模型都在 cifa 的 model_barn。

## 独立模型服务

`web.py --extra-root DIR` 在服务表中增加 PP-OCRv5 server（可用于 OCR 链路）以及只做启停和测速的 SigLIP2、Qwen3-VL-Embedding-2B、Qwen3-VL-Reranker-2B（文本 256 token；核显上另可接收图片）。目录结构：`ppocrv5_server/{det,rec}/1`、`siglip2/{vision,text}/1`、`qwen3vl_embedding/text/1`、`qwen3vl_reranker/text/1`，后三者还需各自的 `tokenizer.json`。Qwen3-VL 两个目录里必须再有 `vision/1` 和 `image/1`（640×480 静态图，重排另需 `embed_tokens_fp16.npy`），服务才会列出，可处理图片并用于多模态建库（`qwen_vl.py`）；缺这些的目录在“按配置更新”时会重新复制；现成文件已放进 cifa `model_barn` 里对应的两个 Qwen3-VL 目录，一键部署会一起复制。

## 多平台与一键部署

- `hub.py` 在 cifa 上运行（用户单元 `campus-hub`，端口 8850）：平台清单、添加平台、一键部署。清单在 `private/hub/platforms.json`。
- `provision.py` 在目标机器的 `~/campus_demo` 下部署代码、模型（经 cifa 从 P1 复制）、虚拟环境和三个用户单元，并在 cifa 上建立 `campus-<id>-web` / `-llm` 隧道。可重复执行。
- 目标机器需要：Intel 核显、docker 权限、python3-venv、约 9 GB 磁盘。部署会执行 `loginctl enable-linger`。
- P1 以外的平台没有独显，回答步骤通过隧道调用 P1 的 B70（`site.json` 中 `llm_remote`）。
- 目标机上有 OpenVINO 格式的 35B 时，可用 `provision.py --llm-dir DIR` 让本机核显经 OVMS 提供回答模型（硬链接到 `models/uhd/llm`，不改原目录；重新部署会沿用）。358H 已如此部署。
- 目标机带自己的 B70 时，大模型和 B70 上的其他模型都在本机运行：部署会复制 P1 的 vLLM 镜像和权重（约 75 GB 磁盘）。不再借用其他机器的模型；没有 B70、也没有 `--llm-dir` 的机器不配置回答模型。多张卡可在“vLLM 启动配置”里选 TP（1/2/4）和 DP（1–4），TP×DP 不超过卡数，从第一张卡起占用。
- 页面没有登录验证。新平台必须给出正确的 SSH 密码，密码不落盘。

## B70 上的小模型

有本机 B70 且由它运行大模型的机器，服务页的 B70 列可以启停小模型。OVMS 行用 `models/uhd/` 下的 GPU 图起独立容器（端口为 CPU 端口加两倍 `--uhd-port-offset`，即 39321–39326），只映射 B70 的 render 节点；Runtime 与 GenAI 行在 B70 上起原生进程。大模型仍是 vLLM。

启动前按 `vram.py` 里的占用值检查剩余显存，不够则拒绝；大模型加载期间不启动小模型。启动大模型时剩余显存须达到所设比例。检查基于启动时刻的读数，运行中缓冲增长不受它约束。

## 发布、更新与单机使用

每台机器自带页面和接口，代码放在 `<根目录>/releases/<版本>/`，`<根目录>/running` 指向当前版本。cifa 上的 `app/`（含 `VERSION` 文件，内容为「提交号 日期」）是发布源。

- **更新**：hub 页面（cifa:8850）每个平台一个「更新」按钮，另有「全部更新」。`update.py` 复制代码和缺少的模型，机器上的 `apply.py` 在没有任务和加载时切换版本、重启页面服务，页面无响应则回退，并恢复之前在运行的进程内模型。容器模型不受影响。
- **单机访问**：页面默认只监听本机（`127.0.0.1:48860`）。在机器上执行 `python ctl.py lan on`，下次更新后同一网络内可打开 `http://<机器IP>:48860/`。页面默认不设口令，任何能打开的人都能启停模型；`python ctl.py token <口令>` 启用口令（浏览器用户名任意），`token --clear` 取消。`lan` 目前只对 provision.py 部署的机器生效。
- **命令行**：`python ctl.py status | list | start <id> | stop <id>`，远程加 `--url`，口令放环境变量 `CAMPUS_TOKEN`。

## 下载指标

“实时负载”面板顶部可下载最近 N 分钟（默认 5，最多 120）的采样：zip 内含每个来源一份 CSV、原样的 `raw.jsonl` 和机器信息 `info.json`。接口为 `GET /metrics.zip?minutes=N`。数值保持采样原始精度。

## 文字生成语音（04 语音输入）

每台机器在 `<root>/private/tts/` 放一次，不随发布包走：

```bash
python3 -m venv venv && venv/bin/pip install --timeout 60 sherpa-onnx numpy
mkdir models && tar -xjf vits-melo-tts-zh_en.tar.bz2 -C models   # k2-fsa/sherpa-onnx releases, tts-models
```

在 CPU 上按需生成（每段单独进程，不占显存）。没装时页面提示“本机未安装语音合成”。

## B-Line 版 Qwen4-35B（第二个大模型，仅 Arc Pro B70）

默认大模型是 vLLM 的 Qwen3.6-35B-A3B-AWQ。B-Line 占用资源多，只是可选项，部署时不自动启动。页面只记住在 02 抽屉里手动选的大模型（该模型在 01 设备框里时一直用它）；没有手动选择时随服务状态自动选：先看状态（在线 > 加载中 > 未启动或故障），状态相同时 vLLM 先于 B-Line（vLLM 加载中而 B-Line 在线时先选 B-Line，vLLM 上线后换回）。

`<root>/models/qwen4-35b-a3b-bline/`（权重，可从 `~/models` 硬链接）加本机 Docker 镜像 `bline:ad1405d-neo26.44` 即出现在 01。
密钥由启停代理生成在 `<root>/private/bline-api-key`。

启动设置（01 里点模型行）：上下文上限 `XEN_CONTEXT`、缓存总量 `XEN_KV_POOL_TOKENS`、显存预算 `XEN_VRAM_CAP_GIB`、预留显存 `XEN_RESERVE`，不设即用引擎默认。B-Line 与 B70 上的其他模型没有固定互斥：能否同时运行只看启动时的剩余显存（B-Line 至少需约 12 GB）。


## 核显上的其他大模型（OVMS）

`<root>/models/llm/<目录>/`（导出的 OpenVINO 模型加 `ovms --configure` 生成的 graph.pbtxt，可从 `~/models` 硬链接）存在即出现在 01，
目录名、端口和镜像见 `igpu_llm.py`。Qwen4-35B 与本机原 35B 二选一；两个 9B 可同时运行。

## NPU 服务（Core Ultra）

有 NPU 的机器在 01 的 NPU 区块列出：BGE 向量与重排（INT8）、Whisper INT8、SigLIP2、Qwen3-VL 向量与重排（有固定形状的图片图；预热只发文字；NPU 上的图文未验证，358H 曾在 NPU 图文测试后失去 SSH，01 设备框、02 节点下拉和单模型测试处都有提示）、PP-OCRv5 识别、PP-OCRv5 server 检测。
NPU 只编译固定形状（`npu.py`）；首次启动编译需几分钟，缓存在 `~/.cache/campus-npu`。
PP-OCRv5 mobile 检测和 server 检测 INT8 在 NPU 上结果不一致或编译失败，没有提供。大模型不做 NPU 版本。
