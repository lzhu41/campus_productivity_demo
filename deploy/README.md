# 一键部署

## 怎么加一个平台

1. 目标机装 Ubuntu 24.04，开 SSH，准备一个有 sudo 权限的用户。
2. 打开 hub 页面（cifa:8850），需要时先在“模型配置”页调整默认勾选。
3. 填名称、IP、用户名、密码，点“一键部署”。缺内核时会自动重启一次。

密码只用于安装本机 SSH 密钥和本次部署的 sudo，不落盘。

## 部署做了什么

| 步骤 | 内容 | 代码 |
|---|---|---|
| 1 系统与驱动 | 只装缺的，已装的不升级不降级：内核（低于 6.17 时装 HWE 并重启）、venv、docker、GPU 运行库、xpu-smi、NPU 驱动、perf、用户组、linger、性能计数权限 | `setup_host.sh` |
| 2 基础模型与镜像 | OVMS 镜像、基础模型、代码、Python 依赖 | `provision.py` |
| 3 按配置表复制模型 | `model_catalog.py` 列出全部模型，hub 的“模型配置”页决定每个平台装哪些 | `provision.install_models` |
| 4 启动 | 用户服务、cifa 上的隧道、模型容器 | `provision.py` |

已有平台在“模型配置”页点“按配置更新”即可补齐新勾选的模型；取消勾选不会删除。平台页的“更新”只更新代码，不复制配置表里的模型。

## 模型来源

模型只从 cifa 的模型仓库 `~/lingyun/model_barn`（以及同机的 `~/zy/LLM`）拷贝，部署和“按配置更新”都不依赖其他平台。仓库根目录的 `barn.json` 记录平台上的每个模型目录对应仓库里的哪个文件夹。

加新模型：按 `model_barn` 的命名规范放入仓库，在 `barn.json` 和 `model_catalog.py` 里各加一条。

## cifa 上需要准备的内容（做一次）

在 `campus_productivity/deploy/` 下：

```bash
bash ../app/deploy/build_bundle.sh bundle     # deb 与 Python wheel（约 11 GB，需能访问软件源）
bash ../app/deploy/collect_models.sh bundle   # 运行镜像；缺的模型补进 model_barn 并生成 barn.json
```

## 现有 5 个平台

| 平台 | 类型 | 内核 | 回答模型 | 部署方式 |
|---|---|---|---|---|
| Core 13700+1xB70（P1，.51） | B70 | 6.17-intel | B70 vLLM 35B | 手工搭建（目录位置不同），可按配置更新，不能用一键部署重装 |
| Core 13700+2xB70（.53） | B70 ×2 | 6.17-intel | B70 vLLM 35B（TP/DP 可配） | 一键部署 + `--own-card` |
| 270K_Plus_B70（.13） | B70 | 6.17-intel | B70 vLLM 35B | 网页一键部署 |
| 358H（.47） | 核显 Arc B390 | 6.18-intel | 核显 35B（OVMS） | 一键部署 + `--llm-dir` |
| 325（.33） | 核显 | 7.0 HWE | 核显 9B INT4 | 一键部署，`site.json` 的 `llm_variant` |

## 尚未验证

- 真正的裸机（无任何驱动）还没有跑过。离线软件包在断网的 `ubuntu:24.04` 容器里装通过，内核和 NPU 包只做了依赖解析；重启和驱动加载要等第一台新机器确认。
- 没有 B70 的新平台（核显大模型路径）没有实机跑过。
- B70 机器若需要装内核，装的是 HWE 7.0；现有 B70 平台用的是 6.17-intel，7.0 上的 B70 没有验证。
