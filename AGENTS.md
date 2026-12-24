# 改这个仓库之前

这里只管一件事：把 PDF 页面转成带位置的文字、公式和表格。书要不要识别、结果存哪、能不能用，由主仓的“证据”决定，不要写进这里。

协作方式、代码和文档的写法，以 Gradus 主仓 `docs/rules/` 为准，和这里有关的是 `code-and-docs.md`、`working-together.md` 和 `evidence.md` 的“导入和识别”。

## 去哪改

| 要改什么 | 位置 |
|---|---|
| 价格、上限、版本号、存储卷名字 | `ocr_serving/config.py` |
| 分批、估价、花费检查 | `ocr_serving/plan.py` |
| 一批识别的步骤 | `ocr_serving/container.py` |
| 结果要满足什么 | `ocr_serving/contract.py`；导出的格式在 `contract_schemas.py` |
| 任务、排队、预算、令牌 | `ocr_serving/service/` |
| 每一页怎么规划、纠错、拼装 | `ocr_serving/rescan/` |

一批的步骤：核对代码指纹 → 整批识别 → 不靠模型的修补 → 没过的页换参数再识别一次 → 转成统一格式 → 逐页检查。检查没过的页交回空页，并列在 `status.failed_page_indexes` 里，主仓只重做这些页。

## 改动时要知道的

**`rescan/` 里一部分文件参与代码指纹。** 名单是 `rescan/runner.py` 的 `_FINGERPRINT_MODULES` 和 `code_fingerprint()` 里列的函数，注释也算在内。改了以后：

1. 算出新值，写进 `config.py` 的 `DT_CODE_FINGERPRINT`：
   `python -c "from ocr_serving.rescan.runner import code_fingerprint as f; print(f())"`
2. 以前做完的书（`done.json`）会在下次运行时重新拼装。不会重新识别，不花钱，但花时间。
3. 命令行和部署在 Modal 上的服务要用同一份代码，旧部署要重新部署。

**改了 `ocr_serving/` 下任何 `.py`，都要更新 `IMAGE_MANIFEST.json`，** 否则不能构建镜像：

```bash
python -m ocr_serving.image_manifest --print > /tmp/manifest.json && mv /tmp/manifest.json IMAGE_MANIFEST.json
```

**接口改动先和主仓商量。** `contracts/` 由代码生成，不手改：改完代码跑 `python scripts/export_contracts.py`。主仓存着一份副本，两边要一起更新，步骤见 [contracts/CONTRACTS.md](contracts/CONTRACTS.md)。

**`ocr_serving/dtshim/` 是主仓几个检查函数的副本，** 路径保持 `deeptutor.…`，因为参与指纹的代码按这个路径引用。主仓改了检查规则，这里要跟着改。不要在这里加别的东西。

**`rescan/stage.py` 的 `fit_name` 在主仓有一份逐字副本，** 主仓的测试会核对它的哈希。要改就两边一起改。

**`rules_version`（`13e4-r1`）和日志名 `scripts.rescan` 是旧名字，** 前者存在已有的结果里，不要顺手改掉。

**`ocr_serving/prompts/` 是模型自带的提示词，** 逐字保留，启动时核对哈希。

## 不能做的

- 不跑会花钱的命令（`run --go`、`modal deploy`、不带 `--dry-run` 的 `structfix`），除非维护者同意。
- 不提交密钥、`.env`、书的内容、扫描页和识别结果。测试只用自己编的文字，或现场生成的 PDF。
- 文件名不传到容器里，只传 sha256。不要在日志里加书名。
- 除了 `ocr_serving/modal_app.py`、`modal_backend.py`、`rescan/structfix_modal.py` 和 `service/` 里连 Modal 的部分，别处不引用 `modal`；要引用也写在函数里面，保证估价和测试不依赖它。

## 测试

```bash
pip install -r requirements-ci.txt
python scripts/export_contracts.py --check
python -m pytest tests
```

不联网，不用 GPU。有 8 条要主仓的代码或 `pdflatex`，没有时自动跳过。要跑和主仓比对的那几条，把主仓的检出目录放进 `PYTHONPATH`，并装好它的依赖。

## 许可

- 自己写的文件用 MIT，开头注明 `MIT-licensed project file`。
- 加依赖或第三方文件，同时更新 [THIRD_PARTY.md](THIRD_PARTY.md)。比 MIT、Apache-2.0、BSD 更严的许可，要维护者先同意。
