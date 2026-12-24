# 文字识别（gradus-ocr）

> [!WARNING]
> **本项目的代码和文档全部由大语言模型（LLM）编写和维护。** 作者不保证功能可靠或有效，请自行核实，并自行承担使用风险。
>
> **正在开发中，还不建议使用或进行二次开发。** 接口随时会变。

> [!IMPORTANT]
> **暂不接受团队外的 Issue 和 PR。**

把扫描版或排版复杂的 PDF 转成带位置的文字、公式和表格。它是 AI 导师 Gradus 的一部分：主仓把 PDF 发过来，这里交回每一页的识别结果；去重、归类、入库、要不要重新识别，都由主仓决定。

识别用 [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3) 模型，跑在云服务 [Modal](https://modal.com) 的 GPU 上。**真正识别要花钱，** 需要自己的 Modal 账号和模型权重，仓库里都不带。

*This is the OCR service of Gradus, an AI tutor. It is under active development, and this documentation is mostly in Chinese.*

## 仓库里有什么

| 位置 | 内容 |
|---|---|
| `ocr_serving/cli.py` | 命令行：估价、识别、清理 |
| `ocr_serving/service/` | 网页接口：提交任务、查进度、取结果、管预算 |
| `ocr_serving/container.py` | 在 GPU 容器里做的事：识别、修补、重试、检查 |
| `ocr_serving/rescan/` | 识别流程本身：规划每一页、读 PDF 自带的文字、纠错、拼成结果 |
| `ocr_serving/modal_app.py` | 部署到 Modal 的定义 |
| `contracts/` | 和主仓之间的接口，见 [CONTRACTS.md](contracts/CONTRACTS.md) |
| `tests/` | 测试，不联网，不用 GPU |

改代码前先读 [AGENTS.md](AGENTS.md)。

## 在本机跑

需要 Python 3.12。

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-ci.txt
.venv/bin/python -m pytest tests
```

估价不联网，也不花钱：

```bash
.venv/bin/python -m ocr_serving plan 某本书.pdf
```

它打印要分几批、多少页、预计多少钱、最坏多少钱。

## 真正识别

先准备三样东西：

- Modal 账号，并在本机登录好（`modal` 自己读凭据，这里的代码不读也不打印）。
- 一个叫 `ovis-weights` 的 Modal 存储卷，里面的 `OvisOCR3/` 目录放模型权重，版本要和 `ocr_serving/config.py` 的 `MODEL_REVISION` 一致。
- 愿意花的钱的上限。

```bash
.venv/bin/python -m ocr_serving run 某本书.pdf --go --max-usd 0.5
```

- 不加 `--go` 只估价。预计花费超过 `--max-usd`（默认 0.5 美元），或最坏情况超过 `--max-usd-worst`（默认 1 美元），直接拒绝。
- 结果写在 `outputs/<run_id>/`：每本书一个目录，里面有 `ocr_pages.json`（内容）、`status.json`（哪些页失败）和 `raw/`（模型原始输出）；失败的书在 `failures.json`。
- 退出码：0 全部成功；1 全部失败或其他错误；2 参数不对或启动前检查没过；3 超出花费上限；4 部分成功。
- 中途被强行结束时，上传的 PDF 可能留在存储卷里，用 `python -m ocr_serving cleanup --run-id <run_id> --go` 删掉。

价格和耗时是按 L40S 实测写死的常数，在 `ocr_serving/config.py`。用别的机器要重新量。

## 部署网页接口

```bash
OCR_SERVING_WEB=1 modal deploy -m ocr_serving.modal_app
```

漏了 `OCR_SERVING_WEB=1`，部署出来就没有网页接口。

要先在 Modal 建一个叫 `gradus-ocr-service` 的 Secret：

| 变量 | 作用 |
|---|---|
| `GRADUS_OCR_SERVICE_TOKEN` | 调用方要带的令牌。没设时除健康检查外的请求都被拒绝 |
| `OCR_TOTAL_BUDGET_USD` | 总预算（美元）。没设时不接任务 |
| `OCR_BUDGET_PERIOD` | `monthly`（默认，每月重算）或 `total`（一直累计） |
| `OCR_JOB_RETENTION_DAYS` | 任务和结果留几天，默认 7 |

预算是这个程序自己记的账，建议在 Modal 账号里再设一道花费上限。

## 许可

自己写的代码用 [MIT](LICENSE)。用到的组件见 [THIRD_PARTY.md](THIRD_PARTY.md)，有两件事要留意：

- **PyMuPDF 是 AGPL-3.0。** 部署出来的服务带着它，所以把服务提供给别人用时，要按 AGPL-3.0 公开你实际运行的完整源码（包括你的改动），或者向 Artifex 买商业许可。
- 可选的公式修补（`rescan structfix`）会把公式截图发给 MinerU 的云服务。用到它并对外提供服务时，要说明用了 MinerU。
