# 第三方组件

自己写的代码用 MIT，见 [LICENSE](LICENSE)。仓库里只带一份别人的东西：OvisOCR3 的两个提示词文件。其余都是安装或构建时才下载的依赖，保留各自的许可。

## 随仓库分发的

| 文件 | 来源 | 许可 |
|---|---|---|
| `ocr_serving/prompts/document_structured.txt`、`document_markdown.txt` | [ATH-MaaS/OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3)，版本 `17f255e2c8ae6d18d5d5edb0a474bd4ed39aef90`，逐字未改 | Apache-2.0，Copyright 2026 Alibaba Cloud，全文在 [ocr_serving/prompts/LICENSE](ocr_serving/prompts/LICENSE) |

`ocr_serving/rescan/` 和 `ocr_serving/dtshim/` 来自 Gradus 主仓，是 Gradus 自己写的代码，用 MIT，不含上游 DeepTutor 的文件。

## 依赖

| 组件 | 版本 | 许可 | 用在哪 |
|---|---|---|---|
| PyMuPDF | 2.1 | **AGPL-3.0**，或 Artifex 商业许可 | 命令行、网页接口、GPU 容器：读 PDF、渲染页面 |
| modal | 1.6.3 | Apache-2.0 | 连接 Modal |
| fontTools | 4.55.3 | MIT | 本机跑识别流程时读字体；没装就跳过那一步 |
| FastAPI | 0.165.0 | MIT | 网页接口 |
| python-multipart | 0.0.34 | Apache-2.0 | 网页接口收文件 |
| defusedxml | 0.7.1 | PSF-2.0 | 装进镜像 |
| PyYAML | 6.0.3 | MIT | PyMuPDF 的依赖 |
| packaging | 26.3 | Apache-2.0 或 BSD-2-Clause | 间接依赖 |
| Pillow | 13.0.0 | MIT-CMU | GPU 容器、测试 |
| huggingface_hub | 1.33.0 | Apache-2.0 | GPU 容器 |
| vLLM | 0.22.1 | Apache-2.0 | GPU 容器的基础镜像 `vllm/vllm-openai:v0.22.1` |
| pytest、jsonschema、markdown-it-py | 见 `requirements-ci.txt` | MIT | 只在测试时用 |
| httpx | 0.29.0 | BSD-3-Clause | 只在测试时用 |

## 自己准备的

| 组件 | 许可 | 说明 |
|---|---|---|
| OvisOCR3 模型权重（基础模型 Qwen/Qwen3.5-0.8B） | Apache-2.0 | 仓库不带，从官方页面下载 |
| MinerU 云服务 | MinerU 的许可和服务条款 | 只有手动运行 `rescan structfix` 时才用，会把公式截图发过去。对外提供的服务用到它时，要在界面或公开文档里写明用了 MinerU |

## AGPL-3.0 的条件

PyMuPDF 没有改过，按安装包原样使用。它和这里的代码装在一起运行，所以整个组合要按 AGPL-3.0 对待：

- 分发装好的镜像，要同时提供完整源码。
- 让别人通过网络使用时，要让他们能拿到实际运行的那一版的完整源码，改过的部分也要公开。

这个仓库公开后，运行没有改过的公开版本，把使用者指向对应的提交就行。改了又不想公开，要买 Artifex 的商业许可。
