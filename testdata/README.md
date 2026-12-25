# 测试输入 / Test inputs

单模型测试（快测、延迟、吞吐）的输入，按类别分目录。页面上的“测试输入”下拉框列出对应目录里的文件；
往目录里加文件即可使用，不用改代码。全部为合成数据。

| 目录 | 用于 | 格式 | 默认 |
|---|---|---|---|
| `llm/` | 日期解析、检索词、回答 | `{"question": "...", "evidence": "..."}` | `meeting_date.json` |
| `embedding/` | 文档向量、查询向量、多模态向量 | `{"texts": ["...", ...]}`，1–32 条 | 文档 `docs_8.json`，其余 `query_1.json` |
| `rerank/` | 重排 | `{"query": "...", "documents": [...]}`，1–32 条 | `docs_10.json`；多模态与 vLLM 版 `docs_4.json` |
| `asr/` | 语音识别 | WAV，16 kHz 单声道 PCM16，不超过 30 秒；同名 `.txt` 是原文 | `zh_10s.wav` |
| `det/` | 文字检测 | PNG，缩放到 736×960 | `notice_page.png` |
| `rec/` | 文字识别 | PNG 单行文字，按高 48 缩放，宽不超过 320 | `line_zh.png` |
| `match/` | 图文匹配 | `{"text": "...", "image": "同目录下的文件名"}` | `shapes.json` |

音频和图片由 `make_media.ps1` 生成（Windows 中文语音 Huihui、微软雅黑）。

页面上传的文件保存在各平台的 `private/testdata/<目录>/`，发版不会删除，不进 git；只能删除上传的文件。

页面上传的文件保存在各平台的 `private/testdata/<目录>/`，发版不会删除，不进 git；只能删除上传的文件。
