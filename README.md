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

**离线与在线流程图**：两条箭头链独立于硬件拓扑，按后端阶段开始、结束、失败和跳过状态刷新。文本入口跳过语音；复用已加载索引时不重复计算建库。OCR 为包含检测和识别的总阶段，首字包含在回答中。短于轮询周期的步骤可直接显示完成。单独建库或问答不会伪造另一条链的执行。

**① 模型服务**：搜索或筛选服务后，在详情核对设备、角色和 URL。启动只加载模型。单服务预热做一次固定合成推理，结果绑定该实例 15 分钟，不替代整链路预热。快测为 3 次，定时基准可选单路延迟或并发吞吐（1–4，受服务上限约束），时长 `duration_s` 默认为 60 秒，可选 1–300 整秒。单测自带独立的合成预热样本，不计入成绩，不启动服务。并发表示客户端在途请求，原生模型子进程串行推理。客户端耗时包括传输和等待，内部推理时间仅在服务提供时显示，启动、冷加载另列。计时从预热完成开始，达到设定时长或收到停止请求后不再补发，等待在途请求结束。尾时为实际测量窗口超出设定时长的部分。P50/P95 取成功请求最近秩，吞吐分母包括失败等待和尾时。导出包含配置、实测窗口、尾时和请求明细。

**② 节点配置**：在 Offline / Online 两张图选择就绪的服务，Tab 聚焦后按 Enter / 空格打开侧栏，Esc 关闭并返回节点。模型与引擎选择即时写入草稿，固定工具只显示说明。预设与当前组合不一致时标记「自定义」。运行和历史结果只读；可返回原草稿，或「复制配置到草稿」后修改。复制仅保留路由，不复制旧耗时。跳过或复用的节点显示配置，不代表本次执行过推理。

**实时负载**：四条折线共用最近 30 秒时轴，悬停对齐原始点与阶段轨。实时接口按物理核求和：每个 P 核先平均其 SMT 线程，再分别合计 P 和 E。每核 100%，上限随物理核数变化；i7-13700 的 P、E 各为 0–800%，两块 GPU 各为 0–100%。缺任一物理核样本时该组留空。原始日志与历史报告仍保留原组均值。内存卡区分系统、共享核显与独立显存。展开可看频率、实际采样间隔、带宽、逐核明细与 N/A 原因。

**常驻服务**：只探测配置允许的 P1 loopback 推理路由，展示脱敏路径与探测时间。OVMS/vLLM 状态来自就绪接口加模型元数据，不扫描其他项目。P1 使用 Docker loopback 端口发布，准备记录绑定 Linux 监听 socket inode；无法辨识实例则拒绝执行。若改用保持监听的反向代理，必须改供真实实例代际标记。原有 12 个 OVMS 和 1 个 B70 vLLM 是外部共享服务，不接管、不停止。外部服务的 Stop 禁用与当前是否空闲无关。需独立配置时，先通过 SSH 操作者入口选同一模型的「托管」项，应用并确认，再在图里显式选择该实例；基线始终指向共享端点。原生服务身份绑定子进程，受管容器还需匹配代理的实例身份。页面不提供推理凭据。

「测速 / Test」只调用该行模型，不使用上传资料。服务检查和原生子进程冷加载单列；预热 1 次后测量 3 次，P50/P95 取热样本最近秩，吞吐按热样本合计工作量除以合计调用时长（含本机传输），不含冷加载。LLM 单测均用独立流式提示，TTFT 为热样本平均，TPS 包括首字等待。OCR 用固定张量，ASR 使用部署方专备 `synthetic.wav`（16 kHz、单声道、43,208 帧）；这些是功能短测，不是基准报告。修改选择会清空行内旧结果，历史记录仍保留当时的模型与设备。

**模型发现**：在下文 `web.py` 命令追加 `--ir-root "$IR_ROOT" --hf-root "$HF_ROOT" --vl-root "$VL_ROOT"`，三个参数仅由管理员指定。清单合并受信配置中的服务、BGE IR、原始 HF 和 Qwen3-VL 权重；「刷新」重新读取，不扫描端口或展示目录。原始 HF、VL 子图仅列原因。BGE IR 目录布局为 `<IR_ROOT>/{bge-large-zh-v1.5,bge-reranker-base,bge-reranker-large}/{fp16,int8}/`，需完整模型与 tokenizer XML/BIN、config.json 和本地 `openvino-genai`（P1 使用 2026.5.1）。OpenVINO Runtime 适配 PP-OCRv5 检测和识别，读取 `--weights` 下 `{det,rec}/1/model.xml` 及对应 `.bin`。仅放置已核实的权重，禁止符号链接。相同型号、精度和设备的原生文档与查询编码共用一个常驻 Linux 子进程，原生精排逐对处理。服务预热、单测、链路和正式任务都使用同一个已加载实例。

**③ 链路测试与预热 → ④ 独立执行**

1. 在图上方选「外围模型用 CPU」或「外围模型用 UHD 770」。两者均使用 OVMS，规划、检索词与最终回答共用 B70 vLLM，工具和 FAISS 使用 CPU。离线图共六步：解析 → OCR → 切块 → 文档向量 → 索引 → 持久化。点击 OCR，在同一侧栏切换检测（det）和识别（rec），分别选择已部署的模型与精度、引擎与设备，可混用 CPU 和核显。只有 OpenCV 预处理与拼接固定在 CPU。快测、定时延迟或吞吐基准只针对当前子模型，结果按任务保存在历史中。文档编码、ASR、查询编码和重排仍可单独修改。保存与恢复只在本浏览器存模型路由。每次提交冻结配置，服务失败不会换设备重试。
2. 空会话先选择离线样例，点击「链路预热」，再点「执行建库」。只读预检不执行推理；试跑可选。新建成功会选中兼容索引，此时再做在线预热和正式问答。若查询模型、精度不同，需手工切换到兼容编码器或重建。离线试跑与预热只处理固定样例或合成图片，完成解析、按需 OCR、分块、编码、建索引、落盘和读回，临时索引随即删除。正式输入也支持授权的 UTF-8 TXT/MD、PDF、PNG、JPEG，每次 1–4 文件、合计 ≤4 MiB、≤12 页、8 万字、256 块。PDF 在预览时按可能需要 OCR 准备，正式执行先取文本层，仅空页和图片调用识别。PDF 需 Linux `poppler-utils` 和 `prlimit`。
3. 在线明确选一个已建索引，查询模型与建库模型和精度必须一致。选择问答或基准测试、文字或单声道 16 kHz PCM16 WAV（≤30 秒）。在线测试与预热使用合成问题或合成音频，读取所选会话索引，执行全链路检索和回答，不保留预热答案；不会自动建库或回退。测试不会签发执行资格。正式任务必须另点执行。
4. 准备有效 15 分钟，路由、任务类型、模态、索引、服务实例或清单变化须重新准备。基准并发 1/2/4（受 `--max-concurrency` 限制），请求 1–24。离线只计总耗时、pages/s、chunks/s 和阶段。在线吞吐为成功请求数除以测量窗口秒数，P50/P95 为成功延迟最近秩；服务预热、链路测试及链路预热均不计入。离线、在线、单测分别筛选历史及下载相应 JSON。历史 8839 对照报告继续使用原始存档的导出。
5. 流程约每 350 ms 读取后端状态，短步骤可能直接显示完成。LLM 吞吐为服务报告的输出 token 数除以该阶段总秒数，不是纯解码速率；缺 usage 不估算。首字为第一个非空内容增量，包含在回答内。检测/识别分别累计 HTTP 推理调用时间，包含在 OCR 总耗时内。BGE 参数量按对应原始权重元素计，35B/A3B 为标称量；GB 按部署模型二进制实际字节数除以十亿，不是运行内存。

仅用于受信环境和授权的非敏感材料。没有账户认证或内置 TLS；会话标识存在标签页 sessionStorage，勿分享、复制标签页或导出敏感结果。服务器只接受本会话索引 ID，按会话独立落盘，最多 64 个会话、各 4 个索引；离线、在线、单测各保留 8 条历史。闲置两小时后在下一次会话访问时回收，重启后不可复用，异常退出可能遗留临时目录。不要将工作区指向任何真实资料库。旧 `/ask` 和整链路入口已移除。

### SSH 操作者入口（仅 Linux P1）

共享页没有启停权限。受保护的管理入口和共享页共用同一个服务注册表、工作槽和实例租约，但不共享浏览器会话。启动 `web.py` 时加 `--operator-socket "$PWD/../private/campus-operator.sock"`（传入前先用 `realpath -m` 规范化为绝对路径）。父目录必须由当前用户独占，socket 不得已存在。管理监听仅接受同 UID 的 Unix 对端，所有写操作校验本地 Host、Origin 和自定义请求头。未启用该选项时无管理入口。不使用网页口令、sudo、Docker socket 或任意宿主命令。

有 P1 SSH 授权的操作者可在可信、单用户电脑执行以下命令，保持终端开启，再打开 `http://127.0.0.1:18837/`（不能用 `localhost`）。不要把本地端口暴露到 LAN。若使用跳板机，其 SSH 账户也必须是获授权的受信账户。

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18837:/home/intel/lingyun/e2e_demo_for_solution/campus_productivity/private/campus-operator.sock intel@P1
```

如 P1 登录密钥仅在跳板机，先登录跳板机，在其私有目录下转发 Unix socket（文件名须未占用），再在本地开启第二跳：

```bash
# On the jump host
ssh -N -o ExitOnForwardFailure=yes -L /home/intel/lingyun/e2e_demo_for_solution/campus_productivity/private/campus-relay.sock:/home/intel/lingyun/e2e_demo_for_solution/campus_productivity/private/campus-operator.sock intel@P1
# On the local computer
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18837:/home/intel/lingyun/e2e_demo_for_solution/campus_productivity/private/campus-relay.sock intel@JUMP
```

操作者可启动或停止本工作台托管的原生实例。服务同一时间仅允许一个重操作，测试、预热和执行期间拒绝停止；不会终止外部共享实例。托管实例最多 4 个，空闲约 30 分钟后释放，停止会核实进程退出和端口释放；显存/内存的全机使用量受其他程序影响，并非释放凭据。页面“占用”仅反映本工作台的使用。服务预热、链路预热及试跑合计限每分钟每会话 10 次、工作台 20 次。退出 SSH 隧道会关闭管理访问，不会重启服务。若异常退出留下 socket，先确认对应服务已退出且无人使用，再由操作者清理该单个残留文件。

### 独立托管与启动配置

**逻辑服务与物理实例**：`/services` 的 `services` 数组按模型（含版本）、精度、框架版本和物理设备分组。每组的 `instances` 才是物理实例清单。组内任一实例在线不意味着所有角色都可用；图中按角色、实际状态和选定实例校验。详情保留各自的 URL、权限、运行/预热状态和核映射。托管槽位未启动不计为已加载，逻辑分组也不会释放已有容器。

P1 上 `BAAI/bge-large-zh-v1.5` INT8 OVMS 的文档与查询在同设备默认共用一个端点：CPU `39121`、UHD `39221`。仅对已适配部署、相同 IR 和 tokenizer、启用归一化的组合合并路由。文档按原批量编码，查询在客户端加一次检索前缀。旧外部查询 `39122`、`39222` 仍为独立、仅查询的兼容项。不同设备不合并，选定实例离线时不切换到其他实例。

独立 CPU/UHD 托管编码器 `39321`、`39421` 同时支持两个角色。高级详情允许另选独立查询实例、单独分配 CPU；启动或应用新容器必须由操作者显式确认独立实例。重复启动同一在线实例或重复应用相同参数直接复用。单服务预热按物理实例记账；离线和在线整链路仍须分别预热。历史导出在 `deployment` 中保留实际物理 ID、逻辑组合、角色及脱敏 URL；旧记录不回写。

当前新版的 P1 私有入口为 `campus-logical.sock`，跳板机对应 `campus-controls-relay.sock`。旧会话保留原历史。授权操作者在可信单用户终端执行以下命令，再访问 `http://127.0.0.1:18839/`：

```bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18839:/home/intel/lingyun/e2e_demo_for_solution/campus_productivity/private/campus-controls-relay.sock intel@JUMP
```

代理仅承认本次进程创建且 ID、标签匹配的实例。维护前先显式停止空闲托管容器，重启代理不会接管残留容器。旧会话继续使用原后端、原索引和历史，页面顶部可另开新版空工作区。

共享页可核对状态、生成 JSON 草稿，不可更改主机。`applied:false` 表示尚未应用；导出不包含目录、镜像凭据、任意命令或自由填写的端点。只有 SSH 操作者可以明确确认启停和应用；应用不是热更新，成功或回滚后都要根据实例身份重新预热。切勿把代理 socket、容器引擎或 SSH 管理面映射到公网。服务探测刷新不覆盖用户尚未提交的草稿。

| 选项 | 限制与生效范围 |
|---|---|
| CPU | 系统自动、物理核总数、P/E 分配；使用进程可用的物理拓扑，同核心的可用 SMT 线程一起选择。不能可靠识别 P/E 时禁止分配 P/E。托管原生进程在模型加载前绑定；托管 OVMS 由容器 cpuset 限制。仅在实际核验后展示生效的逻辑 CPU。 |
| B70 vLLM | 独立启动配置白名单：显存比例 0.50–0.90，上下文 2048/4096/8192，最大并行序列 1–4。这是本项目的保守范围，不是模型理论上限，也不保证所有组合都能装入显存。只显示已核对的当前参数。 |
| MTP | Qwen3.6-35B-A3B-AWQ 权重含 MTP 层，不等于 vLLM v0.35.0 XPU 已可用。此部署未验证该组合，MTP 固定关闭、推测 token 固定 0；服务端拒绝开启，不静默降级。 |

容器代理与 Web 分进程。由获授权的主机操作者在项目 `app` 目录启动代理，Web 仅通过 `--broker-socket` 指向同一私有 socket；不提供该选项则不注册容器托管项。固定端口只绑定 P1 的 `127.0.0.1`：CPU 39321–39326、UHD 39421–39426、B70 39327。仅使用已核实的本地镜像和已配置的只读权重，不从页面接收镜像、文件路径、端口或设备节点。

```bash
SOCK="$(realpath ../private)/campus-managed.sock"
../.venv/bin/python container_broker.py --socket "$SOCK" --weights "$(realpath ../models)"
```

默认不给予 B70 独立启动许可；即使有 SSH 操作者身份也不允许抢占现有显卡。需要管理员先协调维护窗口、确认共享实例已退出并独占资源，再显式启用代理的 `--allow-b70`。不能证明空闲时拒绝启动。不可通过工作台迁移、停止、重配原有外部实例。`--retain-previous` 用于从 P1 旧工作台 48839 平滑切换，保留旧进程与会话至过期；旧会话可读原历史，使用托管容器时需另开新会话。新会话使用独立目录。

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
