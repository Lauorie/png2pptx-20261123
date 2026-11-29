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
| 活代码·流程与合成 | `full_recovery/` | 140 个文件，2.7 万行 | 可改。新功能的默认落点 |
| 活代码·图形分支 | `src/shape_integration/`、`run_shapes.py`、`png2pptx/`、`vendor/native_qwen/`、`experiment/shape_sam_guided/`、`experiment/style_line_sam/`、`experiments/final_shape_critic_20261020/` | 168 个文件，3.9 万行 | 可改。`experiment*` 这两个目录名有误导性：`run_shapes.py` 把 `experiment/shape_sam_guided` 加进导入路径，并把这三个目录复制进任务目录，它们是图形分支的一部分 |
| 活代码·入口与工具 | `run_ppt.py`、`scripts/`、`deploy/standalone/` | | 可改 |
| 活代码·转接层 | `chat_to_messages_adapter/`、`images_edits_adapter/` | 8 个文件 | 可改。独立进程，不导入其他分区 |
| 测试 | `tests/`、`tests_text_backend/` | 约 200 个文件，3.3 万行 | 可改 |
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
`tests/` 里还有 17 个旧测试文件自己往路径里加 `experiment/` 下的目录，待清理。

## 4. `full_recovery/` 内部

154 个模块平铺在一层，文件名前缀就是模块边界。新模块按下表取前缀；
`tests/test_module_groups.py` 读的就是这张表：每个模块必须恰好属于一组（写出全名的条目优先于通配），
表里的每个条目也必须还对得上模块。

| 前缀 | 职责 | 入口模块 |
| --- | --- | --- |
| `prepare*`、`fresh_*`、`*_resume`、`pipeline`、`api_worker`、`split_coordinator`、`resume`、`advance_shape`、`branches_only`、`case_slots`、`pipeline_cases`、`split_phases`、`shape_entry`、`renderer_probe`、`stream_merge` | 准备、冻结、调度、续跑 | `prepare`、`api_worker` |
| `api_*`、`request_*`、`transport_retry`、`service_endpoints`、`inference_profile` | 模型请求的转发、限额、重试、复用 | `api_gateway` |
| `text_*`、`formula_text`、`math_alphabets`、`fonts`、`glyph_alignment` | 文字：读取、定位、遮挡、补漏、排版 | `text_stage`（分发）→ `text_stage_paint`、`text_stage_repairs` |
| `source_*` | 以原图像素为准的归属判断 | `source_ownership` |
| `choice_*`、`quality_choice`、`line_group_choice`、`line_identity` | 两个分支恢复出同一条线时，选哪一个 | `quality_choice.review` |
| `duplicate_*`、`handoff`、`scene_parts`、`shape_duplicates`、`node_terminal_ownership` | 分支之间的重复对象对账 | `handoff.reconcile` |
| `arrow_*`、`compound_routes`、`external_arrow_products`、`stroke_measure` | 箭头：冻结、修复、样式 | `fresh_arrow` |
| `image_*`、`texture_*`、`asset_occlusion`、`foreground_candidates`、`surface_patterns` | 位图素材的决定、编辑、层级 | `image_assets.review` → `image_review_owner` → `image_owner_choice`、`image_asset_make` |
| `compose*`、`merge_*`、`residual`、`native_*` | 合成：把各分支的原生对象写进一个 PPT | `merge_existing` → `merge_prepare`、`merge_case` |
| `json_files`、`atomic_json`、`stroke_geometry`、`part_extent` | 不依赖包内其他模块的基础工具 | |
| `fidelity`、`text_fidelity`、`text_reader`、`replay_composition`、`shape_replay`、`shape_experiment`、`timeout_experiment` | 评分与重放工具 | |

**为什么不分子包**：任务目录里冻结的代码、续跑时按名字补的文件、重放时按旧清单刷新的文件，
用的都是 `full_recovery/<模块>.py` 这个路径；`text_stage.py`、`api_worker.py` 等还以脚本方式按路径启动。
把模块搬进子目录会让所有已完成的任务不能再重放或续跑，而重放是合成阶段最便宜的验证手段。
所以边界用前缀表达、用上面的测试守住，不用目录。

**依赖方向**：基础工具不导入包内任何模块；入口模块可以导入同组和基础模块；
`quality_choice`、`handoff`、`image_assets`、`source_ownership`、`compose` 这几个入口
为了兼容旧调用方，会把已拆出去的名字再导出一遍（带 `# noqa: F401` 的那些导入行）。
**新代码直接从定义它的模块导入，不要经过再导出。**

结构欠账（记在 `tests/architecture_allowances.json`，只许减少）：

- **循环导入：0 对**（治理开始时 12 对）。`tests/test_architecture.py` 不允许出现新的。
- **超过 400 行的文件：0 个**（治理开始时 35 个）。`tests/test_architecture.py` 不允许出现新的。
  最后拆的几个：
  - `png2pptx/full_pipeline.py`（874 → 380 行）：项目里没有任何代码、脚本或测试引用它，所以**没法靠运行来验证**。
    拆法只搬不改：辅助函数进 `full_pipeline_ownership.py`，类 `FullImageRunner` 的方法分两组进
    `full_pipeline_refine.py`、`full_pipeline_discovery.py` 作为它的两个基类。核对方式是逐个定义比较拆分前后的语法树（24 个全同）、
    模块能导入、`--help` 能运行。它是不是该删，仍由负责人决定。
  - `experiment/` 下原有五个已拆：三个脚本把不依赖其余部分的定义搬到同目录的 `*_parts.py` / `evaluate_metrics.py`，原模块按原名导回；两个测试文件各分成两个，测试体一行未动。拆分前后 `experiment/shape_sam_guided` 自带测试都是 25 通过、9 失败，失败的测试名单相同（这 9 条不在主测试集里，治理前就失败，未查）。

  已经拆开的几个大块，拆法可以照着做：
  - `styling/controller.run_case`（1104 → 314 行）：先把内层函数隐式读取的 `numeric_only` 改成显式的纯函数
    `controller_findings.numeric_findings_only`（带测试），其余全部用 `lift.py` 原样搬成 `controller_*` 各阶段模块。
  - `fitting/source_primitives.register`（388 → 191 行）：外层循环里的四个内层循环各成一个函数（`source_primitive_steps`）。
  - `run_shapes.py`（735 → 325 行）：拆成同目录的 `run_shapes_prepare`、`run_shapes_case`、`run_shapes_io`。
    它以脚本方式运行，拆出去的模块不能反过来导入它；按文件名复制它的两处（续跑、重放）
    改为调用 `full_recovery/shape_entry.shape_entry_files`，新增 `run_shapes_*.py` 会自动带上。
  - `fitting/control._process_object`（600 → 136 行）：循环前、循环后各抽成函数；循环体里那处提前返回留在循环里，
    其后的部分用 `lift.py loop --from 行号` 抽成 `control_revision.run_revision`（每轮一个函数）。
  - `styling/native_stroke.py`（983 → 387 行）：测量和线型分类搬到 `native_stroke_profiles`、`native_stroke_pattern`，
    `NativeFitter.fit` 的分支抽到 `native_stroke_fit`。

  **拆模块前先查这三件事**（都是这次治理中实际踩到或查到的）：
  1. **有没有代码按文件名给它取指纹。** `styling/controller_policy.style_policy` 和 `NativeFitter.identity`
     用源文件的哈希决定旧结果能不能复用。代码搬到新文件而指纹没跟上，改新文件就不会让旧结果失效，
     而所有测试照样通过。现在这两处都按"模块族"取指纹（`styling/code_family.py`：`stem.py` 加所有 `stem_*.py`），
     所以**从这些模块拆出来的新模块要用 `原名_` 作前缀**。
  2. **有没有代码按文件名单独复制它。** `run_shapes.py` 及其 `run_shapes_*.py` 由 `full_recovery/shape_entry.py` 统一列出；
     `full_recovery/arrow_reply_repair.py` 和 `text_recovery_policy.py` 会把自己的源码写进任务目录单独执行，
     只能导入标准库，不能拆（`tests/test_self_contained_modules.py` 守着）。
  另外，**不要对被拆的原模块跑 `ruff --fix` 清理未用导入**：别的模块和测试经由它导入的名字会被一起删掉。
  `tests/test_imports_resolve.py` 会静态检查项目内每个 `from X import 名字` 是否还找得到。
  3. **有没有测试用 `patch('模块.名字')` 替换它调用的函数。** 调用点搬走后，替换要指向新的模块，
     否则替换悄悄失效（测试可能照样通过）。搬之前 `grep -rn "模块名\." tests/`。
- **长函数**：150 行以上的函数（含方法和内层函数）还有 50 个，逐个记在允许清单里，不许新增、不许变长。`python scripts/lift.py` 的四个命令可以不改函数体地拆它们（见 AGENTS.md）。
- **类型注解**：910 个函数缺完整注解（最早记录 1535）。总数记在允许清单里，只许减少，所以新写的函数必须带注解。
  其中 579 个是 2026-11-29 按"测试集运行时实际观察到的类型"补的：用 `sys.monitoring` 记录每个函数被调用时各参数和返回值的类型，
  只有当一个函数缺的每一处都能由观察结果唯一确定时才补，否则整个函数不动。
  工具是 `scripts/observe_types.py` 和 `scripts/annotate_observed.py`（用法见 AGENTS.md，测试在 `tests/test_annotate_observed.py`）。
  完整任务的子进程也能记录，且不必改共享 Python 环境：在别处另建一个虚拟环境，用一个 `.pth` 文件把共享环境的 site-packages 接进来并导入记录器，再用 `PNG2PPTX_CPU_ENV` 指向它跑 `run_job.sh`。只在测试和完整任务里都没被调用过的函数不补。
  **这些注解是下界**：写的是测试里见过的类型，函数实际能接受的可能更宽（例如标成 `int` 的参数也许接受 `float`，
  标成 `str` 的路径也许接受 `Path`）；容器只写到 `List[Any]`、`Dict[str, Any]` 这一层。发现偏窄就直接改宽。
  剩下的 910 个要么没有被调用到，要么观察到的类型不唯一。
- **一处潜伏的未定义名字**：`src/shape_integration/pipeline.py` 的 `run_case` 在第二轮补漏时引用 `scene`，
  而它只在一个内层函数里赋值过（`ruff check --select F821` 报出）。已完成的任务日志里都没有触发，
  说明这条路径实际没走到。修它会改变图形分支的行为，要配一次完整任务验证，没有改。
- **12 条已知失败的测试**：逐条原因见 `tests/KNOWN_FAILURES.zh-CN.md`。

排版由 `scripts/normalize.py` 统一（一行一条语句，行宽 120）。它只在语法树不变时才写回文件；
`python scripts/normalize.py --same-as <提交>` 可以对任何一次整理重新验证。

## 5. 改完怎么确认

| 改了什么 | 至少要做 |
| --- | --- |
| 任何代码 | `scripts/check_suite.sh`：分两个进程跑 `tests/` 和 `tests_text_backend/`，与 `tests/known_failures.txt` 比对，有新增失败就返回非零 |
| 文件改名、搬家、新增目录 | 同上，其中 `tests/test_architecture.py` 会检查分区规则；再跑 `python scripts/check_prepare.py` |
| 合成阶段（`full_recovery/` 里文字、位图、归属、合成相关） | 再做一次"只重放合成阶段"，见 DEPLOYMENT.zh-CN.md 第 6 节同名小节 |
| 图形、文字、箭头分支本身 | 再跑一次完整任务 |

`tests/known_failures.txt` 是交接时就存在的失败，这份清单只许变短。交接时 61 条：
16 条是测试机没有任务运行时的渲染环境（已由 `tests/conftest.py` 补上），
25 条是文字分支的测试被放在了错的导入树下（已搬到 `tests_text_backend/`），之后又修掉或查明 8 条，现在剩 12 条，
逐条原因见 `tests/KNOWN_FAILURES.zh-CN.md`。

**读重放结果时要知道的两件事**（2026-11-28 查明）：

- 重放不是逐位可复现的。图像编辑服务对同一个请求每次返回的像素都不同（对比过 7 次运行，
  同一贴图的原始输出没有一次相同）；另有少数评审请求每次都重新问模型（第一次回复被校验拒绝过的请求不进缓存）。
  所以 21 张图的均分在 0.911–0.914 之间浮动，单张图偶尔会差 0.04。
  偶尔会大得多：2026-11-29 一次重放里，`image` 的背景贴图被编辑器画到了画布边缘（59 个边缘像素非白），
  按"编辑结果碰到画布边缘就拒收"的规则整张丢弃，这张图从 0.945 掉到 0.600，均分掉到 0.896；
  同一份代码立刻重跑，恢复到 0.947 / 0.914。判断方法：比较两次运行里该贴图目录下的 `source.png` 和 `decision.json`
  是否相同，再看有没有 `edited_rejected_canvas.png`。输入相同而编辑结果被拒，就是编辑器波动，重跑一次即可确认。
  （被拒后不重试、直接丢掉整张背景，是现行规则；要不要加重试由负责人决定。）
- 因此不要用"分数没变"证明一次重构没改行为，也不要因为一张图的分数变了就认定回归。
  要比的是决定：同一张图的 `texture_fallback/audit.json`、`ownership.json` 去掉像素相关字段后是否相同，
  不同的那一项是不是来自一次新的模型调用（请求目录里没有 `reuse.json`）。
- 重放按"旧任务的图形代码 + 项目里现有的同名文件和新增的兄弟模块"准备代码；新建子目录不会被带上。

## 6. 治理路线

按顺序做，每一步都保持第 5 节的检查通过：

1. **立规矩**（已完成）：本文、AGENTS.md、`tests/test_architecture.py`、`scripts/check_suite.sh`、已知失败清单入库。
2. **测试可信**（进行中，61 → 20）：消除同名包冲突造成的顺序依赖，把已知失败清零或逐条写明原因。
3. **确认并清理不用的代码**：用一次真实任务记录实际导入的模块，据此删掉没被用到的；`experiment*` 目录改成名副其实的名字。
4. **消除循环导入**（已完成，12 → 0）。
5. **拆大文件**（大部分完成，35 → 上表所列）：按函数搬移和不改函数体的提升都做完了，
   剩下的要改代码才能拆，原因见第 4 节。每拆一个都要配一次完整任务验证。
6. **排版归一**（已完成）。**类型注解和 docstring**（未开始）：逐组进行，先做入口模块。
7. **`full_recovery/` 分包**（未开始）：前缀已经整齐，等长函数拆完再把每个前缀变成子包；
   现在动会让所有调用方和 `prepare.py` 的按名复制同时改，收益不抵风险。
