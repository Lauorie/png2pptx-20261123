# 代码库结构与治理规则

这份文档回答三个问题：代码在哪里、哪些能改、改完怎么确认没坏。部署和运行见
[DEPLOYMENT.zh-CN.md](DEPLOYMENT.zh-CN.md)，给自动化开发者的操作守则见 [AGENTS.md](AGENTS.md)。

文中的数字统计于 2026-11-28，规则由 `tests/test_architecture.py` 强制。

## 1. 一次转换怎么流过代码

```
deploy/standalone/run_job.sh
  └─ scripts/prepare_forward.py ─ run_ppt.py --prepare --api
       └─ full_recovery/prepare.py、prepare_api.py
            把本次任务要用的代码复制并冻结到 <任务目录>/code 和 <任务目录>/backends
  └─ <任务目录>/code/ppt_worker.py ─ full_recovery/api_worker.py
       ├─ api_gateway.py        本机网关，所有模型请求经它转发、限流、重试、记账
       ├─ 图形分支              run_shapes.py + src/shape_integration/{fitting,styling}
       ├─ 文字分支              <任务目录>/backends/text（冻结副本）+ full_recovery/text_stage.py
       ├─ 箭头分支              <任务目录>/backends/arrow_implementation（冻结副本）
       └─ 合成                  full_recovery/merge_existing.py → handoff、source_ownership、
                                quality_choice、image_assets、compose
```

三个分支并行，各自只读原图，互不读对方的结果；合成阶段第一次把三者放到一起。

**任务运行的是任务目录里的副本，不是仓库。** `prepare.py` 用 `copytree` 整体复制
`full_recovery/`，并按文件名复制 `run_ppt.py`、`scripts/ppt_worker.py`、`scripts/lo_guard.py`
和 7 个 `tests/test_full_*.py`。给这些文件改名或搬家必须同时改 `prepare.py`。

## 2. 目录分区

| 分区 | 路径 | 规模 | 规则 |
| --- | --- | --- | --- |
| 活代码·流程与合成 | `full_recovery/` | 112 个文件，1.8 万行 | 可改。新功能的默认落点 |
| 活代码·图形分支 | `src/shape_integration/`、`run_shapes.py`、`png2pptx/`、`vendor/native_qwen/`、`experiment/shape_sam_guided/`、`experiment/style_line_sam/`、`experiments/final_shape_critic_20261020/` | 168 个文件，2.5 万行 | 可改。`experiment*` 这两个目录名有误导性：`run_shapes.py` 把 `experiment/shape_sam_guided` 加进导入路径，并把这三个目录复制进任务目录，它们是图形分支的一部分 |
| 活代码·入口与工具 | `run_ppt.py`、`scripts/`、`deploy/standalone/` | | 可改 |
| 活代码·转接层 | `chat_to_messages_adapter/`、`images_edits_adapter/` | 8 个文件 | 可改。独立进程，不导入其他分区 |
| 测试 | `tests/` | 198 个文件，2.2 万行 | 可改 |
| **冻结·文字后端** | `backends/reference/shape_text_glm_geometry_20261019/` | | **不改**。需要改行为时在 `full_recovery/` 写适配，由 `prepare.py` 在任务副本上安装 |
| **冻结·箭头后端** | `third_party/arrow_geometry/`、`backends/reference/arrow_*` | | **不改**。同上，见 `arrow_renderer_probe.py` 的做法 |
| **冻结·第三方** | `deploy/sam/vendor/`、`deploy/sensenova/` | 44 万行 | **不改** |
| 用途未确认 | `run.py`、`run_complete.py`、`run_arrows.py`、`run_images.py`、`run_styling.py`、`run_texts.py`，以及 `experiment/`、`full_recovery/` 里没有测试也没有被导入的模块 | | 部署脚本不调用它们，但有些文件名出现在冻结清单里（如 `src/shape_integration/styling/runner.py` 把 `run.py` 列入哈希）。删除前要有运行时证据。不要在上面加新代码 |
| 来源记录 | `provenance/` | | 交接时的清单，只读 |

冻结区为什么不能直接改：`prepare.py` 记录这些文件的 SHA256，并在任务副本上按**原文字符串**
打补丁（`full_recovery/prepare.py` 第 39 到 135 行）。原文一变，补丁就对不上。

## 3. 同名包有两份

`shape_integration` 这个包名下有两棵不同的树：

| | 顶层 `src/shape_integration/` | 冻结的 `backends/reference/shape_text_glm_geometry_20261019/src/shape_integration/` |
| --- | --- | --- |
| 谁在用 | 图形分支、合成阶段 | 文字分支 |
| `texts/` | 8 个文件，旧版 | 49 个文件，新版 |
| `fitting/`、`styling/` | 37 和 21 个文件，新版 | 20 和 14 个文件，旧版 |

同一个进程只能导入其中一份，谁先进 `sys.path` 谁赢。流程里靠"每个分支一个进程"隔开，
测试也照此办理，**一棵树一个目录、一个进程**：

| 目录 | 导入的树 | 放什么 |
| --- | --- | --- |
| `tests/` | 顶层 `src/` | 图形分支、合成阶段、流程调度的测试 |
| `tests_text_backend/` | 冻结的文字后端 | 在文字分支进程里运行的 `full_recovery/text_*`、`source_text_*`、`formula_text` 等模块的测试 |

导入路径由各目录的 `conftest.py` 设置，测试文件自己不改 `sys.path`。
`tests/` 里还有 44 个旧测试文件自己改路径，所以其中一部分的结果仍与运行顺序有关
（`tests/test_generalized_composition.py` 在全量里失败 4 个，单独跑失败 24 个），待清理。

## 4. `full_recovery/` 内部

112 个模块平铺在一层，按文件名前缀大致分成下面几组。前缀就是现在的模块边界：

| 前缀 | 模块数 | 职责 |
| --- | --- | --- |
| `prepare*`、`fresh_*`、`*_resume`、`pipeline`、`api_worker`、`split_coordinator` | 16 | 准备、冻结、调度、续跑 |
| `api_*`、`request_*`、`transport_retry`、`service_endpoints`、`inference_profile` | 10 | 模型请求的转发、限额、重试、复用 |
| `text_*`、`formula_text`、`math_alphabets`、`fonts`、`glyph_alignment` | 33 | 文字：读取、定位、遮挡、补漏、排版 |
| `source_*` | 14 | 以原图像素为准的归属判断 |
| `arrow_*`、`compound_routes`、`external_arrow_products`、`stroke_measure` | 14 | 箭头：冻结、修复、样式 |
| `image_*`、`texture_*`、`asset_occlusion`、`foreground_candidates`、`surface_patterns` | 10 | 位图素材的决定、编辑、层级 |
| `handoff`、`merge_existing`、`quality_choice`、`compose`、`line_*`、`shape_duplicates`、`residual`、`native_*` | 13 | 合成：对账、去重、选择、写出 PPT |
| `fidelity`、`text_fidelity`、`text_reader`、`replay_composition` | 4 | 评分与重放工具 |

已知的结构欠账（都记在 `tests/test_architecture.py` 的允许清单里，只许减少）：

- **12 对循环导入**，集中在 `prepare`（4 对）、`handoff`（3 对）、`image_assets`（2 对）。
- **7 个超过 400 行的文件**：`quality_choice.py` 1487 行、`image_assets.py` 916、`handoff.py` 832、
  `source_ownership.py` 808、`compose.py` 471、`api_gateway.py` 425、`text_occlusion.py` 418。
- **代码风格是压缩式的**：一行多条语句（全包 1457 个分号）、616 个函数里 393 个没有 docstring、
  489 个没有返回类型。新代码不要沿用，见 AGENTS.md。

## 5. 改完怎么确认

| 改了什么 | 至少要做 |
| --- | --- |
| 任何代码 | `scripts/check_suite.sh`：分两个进程跑 `tests/` 和 `tests_text_backend/`，与 `tests/known_failures.txt` 比对，有新增失败就返回非零 |
| 文件改名、搬家、新增目录 | 同上，其中 `tests/test_architecture.py` 会检查分区规则；再跑 `python scripts/check_prepare.py` |
| 合成阶段（`full_recovery/` 里文字、位图、归属、合成相关） | 再做一次"只重放合成阶段"，见 DEPLOYMENT.zh-CN.md 第 6 节同名小节 |
| 图形、文字、箭头分支本身 | 再跑一次完整任务 |

`tests/known_failures.txt` 是交接时就存在的失败，这份清单只许变短。交接时 61 条：
16 条是测试机没有任务运行时的渲染环境（已由 `tests/conftest.py` 补上），
25 条是文字分支的测试被放在了错的导入树下（已搬到 `tests_text_backend/`），现在剩 20 条。

## 6. 治理路线

按顺序做，每一步都保持第 5 节的检查通过：

1. **立规矩**（本次）：本文、AGENTS.md、`tests/test_architecture.py`、`scripts/check_suite.sh`、已知失败清单入库。
2. **测试可信**（进行中，61 → 20）：消除同名包冲突造成的顺序依赖，把已知失败清零或逐条写明原因。
3. **确认并清理不用的代码**：用一次真实任务记录实际导入的模块，据此删掉没被用到的；`experiment*` 目录改成名副其实的名字。
4. **`full_recovery/` 分包**：按第 4 节的前缀拆成子包，消除循环导入。
5. **拆大文件**：从 `quality_choice.py` 开始，每个文件降到 400 行以内。
6. **风格归一**：类型注解、docstring、一行一条语句，逐包进行。
