# PNG → 可编辑 PPTX

输入一张 PNG（论文插图、流程图、示意图），输出一份可以在 PowerPoint 里逐个编辑的 PPTX：图形是原生形状，箭头是原生连接线，文字是文本框，无法还原成形状的部分保留为图片。

系统分别恢复图形、箭头和文字，再统一处理重复、遮挡和层级。识别和推理调用外部多模态大模型，定位和轮廓由本地的 SAM3 服务提供。

## 现状

- **能做的**：在一台带 GPU 的 Linux 机器上，用命令行把一个目录里的 PNG 转成 PPTX。2026-11-29 在一台全新机器上从 `main` 从零搭建并跑通，空机器到能跑转换约 16 分钟。
- **还没有的**：HTTP 接口、任务队列、镜像。多个 worker 同时运行只验证过四个（2026-12-02，部署说明第 6 节）。作为服务上线还要做的事列在[部署说明第 9 节](DEPLOYMENT.zh-CN.md#9-后端接入清单)。
- **质量**：结果需要人看。任务状态 `completed` 只表示流程走完，不表示还原得好；同一张图重跑结果也不完全一样。接入前请读[部署说明第 7 节](DEPLOYMENT.zh-CN.md#7-已知限制)。

## 文档

| 你要做什么 | 读哪一份 |
| --- | --- |
| 部署、运行、上线 | [DEPLOYMENT.zh-CN.md](DEPLOYMENT.zh-CN.md)。第 2 到 6 节是搭建和验收（第 6 节有全部评测记录），第 7 节是已知限制，第 9 节是上线清单 |
| 改代码 | [ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)（代码怎么分区、一次转换怎么流过）和 [AGENTS.md](AGENTS.md)（开发守则、提交前的检查） |
| 看测试里已知的失败 | [tests/KNOWN_FAILURES.zh-CN.md](tests/KNOWN_FAILURES.zh-CN.md) |
| 查原作者的交接记录 | [provenance/](provenance/)，其中 [README.original.zh-CN.md](provenance/README.original.zh-CN.md) 是原来的 README，讲的是原集群（rjob、gpfs 挂载）上的用法，集群外不适用 |

`GLM_PARAMETERS.zh-CN.md` 是原作者按 GLM 整理的运行参数，现在默认的模型已经换成 `gpt-6-luna`，实际参数以部署说明第 4 节的环境变量表为准。

## 系统组成

一次转换由一个 CPU worker 进程驱动，它调用三个常驻服务：

| 组件 | 作用 | 资源 |
| --- | --- | --- |
| CPU worker | 调度图形、文字、箭头三个分支，合成 PPTX | CPU |
| 多模态大模型 | 三个分支的识别与推理 | 外部 API，OpenAI 兼容的 `/chat/completions`，默认 `openai/gpt-6-luna` |
| SAM3 服务 | 定位、轮廓、mask | 1 张 GPU，建议 16 GB 显存 |
| 图片编辑 | 图片素材的编辑与补全 | 外部图片模型，经仓库里的转接层调用，默认 `google/gemini-nano-banana-2.1` |

三条约束（细节见部署说明第 1 节）：

- worker 和 SAM3 必须能以**相同的路径**看到任务目录。
- worker 需要 root，并占用本机端口 18188；并行靠一个 worker 一个容器，或者同机多个 worker 各设 `PNG2PPTX_GATEWAY_PORT`。
- 密钥只从文件读取（`PNG2PPTX_API_KEY_FILE`），仓库里没有密钥。

## 快速开始

下面是全新机器上实测过的最短路径：Ubuntu 22.04、Python 3.12、一张 NVIDIA GPU，图片编辑用外部模型。每一步的说明、可调的参数和踩过的坑都在部署说明里，这里只列命令。

**1. 取代码和两个不进 git 的大文件**

```bash
git clone https://github.com/Lauorie/png2pptx-20261123.git png2pptx && cd png2pptx

# 渲染器、字体、兼容库（1.2 GB），解出 .runtime/ 下的五个目录
curl -fL -C - --retry 5 -o runtime_bundle_20261129.tar \
  https://huggingface.co/Laurie/png2pptx-runtime/resolve/main/runtime_bundle_20261129.tar
tar xf runtime_bundle_20261129.tar

# SAM3 权重（9.4 GB）
mkdir -p weights/sam3_best_epoch7
H=https://huggingface.co/Laurie/png2pptx-20261123/resolve/main/sam3_best_epoch7
curl -fL -o weights/sam3_best_epoch7/best.json $H/best.json
curl -fL -C - --retry 5 -o weights/sam3_best_epoch7/best.pt $H/best.pt
```

两个文件的 SHA-256 和核对方法见部署说明第 2 节。

**2. 建两个 Python 环境**

```bash
# worker 环境，约 2 分钟
python3.12 -m venv /opt/shape-cpu
/opt/shape-cpu/bin/pip install -r deploy/standalone/requirements.worker.txt
apt-get install -y fontconfig libnss3 libcairo2 ca-certificates

# SAM3 环境，约 13 分钟，主要是下载
PNG2PPTX_SKIP_SENSENOVA=1 PNG2PPTX_BASE_PYTHON=$(command -v python3.12) \
  bash deploy/standalone/setup_gpu_envs.sh /data/png2pptx-envs
```

**3. 自检**（不需要 GPU 和大模型）

```bash
export PATH=/opt/shape-cpu/bin:$PATH
python scripts/check_prepare.py    # 输出 "passed": true
python scripts/check_render.py     # 输出里没有失败项
```

**4. 启动两个常驻服务**（都在前台运行，交给 systemd、supervisor 或容器托管）

```bash
# SAM3，端口 18103，约半分钟到 1 分钟就绪；curl http://127.0.0.1:18103/health 查看
PNG2PPTX_SAM_PYTHON=/data/png2pptx-envs/sam3/bin/python \
  bash deploy/standalone/start_sam.sh /data/png2pptx-runs/sam

# 图片转接层，端口 18300
PNG2PPTX_IMAGE_UPSTREAM_BASE_URL=https://<网关>/api/v1 \
PNG2PPTX_IMAGE_MODEL=google/gemini-nano-banana-2.1 \
PNG2PPTX_IMAGE_KEY_FILE=/path/to/api_key \
PNG2PPTX_IMAGE_USAGE_LOG=/data/png2pptx-logs/image_usage.jsonl \
  bash deploy/standalone/start_image_adapter.sh
```

**5. 转换**

```bash
export PNG2PPTX_API_BASE_URL=https://<网关>/api/v1
export PNG2PPTX_API_KEY_FILE=/path/to/api_key        # 权限 0600
export PNG2PPTX_SAM_URL=http://127.0.0.1:18103
export PNG2PPTX_IMAGE_EDIT_URL=http://127.0.0.1:18300/v1

bash deploy/standalone/run_job.sh /data/jobs/123/images /data/jobs/123/run
```

第一个参数是放 PNG 的目录，第二个参数是任务目录，必须是不存在的新路径。退出码为 0 表示全部成功。

## 结果

在 `<任务目录>/delivery/` 下，每张图一个子目录：

| 文件 | 内容 |
| --- | --- |
| `<名字>/combined.pptx` | 可编辑的 PPTX |
| `<名字>/preview.png` | PPTX 的渲染图 |
| `<名字>/comparison.png` | 原图与渲染图的对比，看质量先看它 |
| `<名字>/validation.json` | 这张图的校验记录 |

进度和最终状态在 `<任务目录>/status.json` 的 `state` 字段，结束后为 `completed` 或 `failed`。日志在 `<任务目录>/logs/`。

给结果打分（不调用模型，只比像素，不识字）：

```bash
python scripts/score_delivery.py <任务目录>
```

## 评测结果

全部用默认设置（`openai/gpt-6-luna`、推理强度 `medium`、图片模型 `google/gemini-nano-banana-2.1`）。原始记录和逐项分析在部署说明第 6 节。

**怎么打分**

| 分数 | 工具 | 量的是什么 | 量不到什么 |
| --- | --- | --- | --- |
| 像素分 | `scripts/score_delivery.py` | 把幻灯片的渲染图和原图逐像素比：原图轮廓找得到的比例、渲染图轮廓有依据的比例、颜色、局部明显不对的小块。不调用模型 | 不识字，文字认错基本不扣分；对箭头虚实不敏感 |
| 文字分 | `scripts/score_text.py` | 让视觉模型分别抄录原图和渲染图上的文字，比较两份抄录的内容 | 不比较位置，文字放错地方或重影看不出来；读数自身有噪声 |

两个分数都是 0 到 1，越高越好。它们只用来发现明显的失败和大幅的变化，**不能代替人看 `comparison.png`**。

**两组图上的成绩**

| 图集 | 张数 | 导出 | 像素分均值 | 像素分最低的一张 | 文字分均值 | 用时 |
| --- | --- | --- | --- | --- | --- | --- |
| 开发用图 | 21 | 21/21 | 0.914 | 0.622 | 0.980 | 约 73 分钟 |
| 留出的图，第一次 | 10 | 10/10 | 0.874 | 0.652 | 0.934 | 45.7 分钟 |
| 留出的图，第二次 | 10 | 10/10 | 0.897 | 0.740 | 0.944 | 47.4 分钟 |
| 留出的图，两次平均 | 10 | | 0.885 | | 0.939 | 46.5 分钟 |

开发用图那一行是其中一次任务。同样 21 张图的另外四次任务，像素分均值在 0.898 到 0.912 之间，最低的一张在 0.617 到 0.711 之间。留出的十张比开发用图低约 0.03（像素）和 0.04（文字）。两次任务里模型请求没有失败，也没有被上游限流。

留出的十张逐图（第一次 / 第二次）：

| 图 | 像素分 | 文字分 |
| --- | --- | --- |
| `image-a` | 0.833 / 0.872 | 0.942 / 0.983 |
| `image-b` | 0.813 / 0.831 | 0.849 / 0.878 |
| `image-c` | 0.935 / 0.970 | 0.991 / 0.986 |
| `image-d` | 0.824 / 0.740 | 0.990 / 0.966 |
| `image-e` | 0.903 / 0.846 | 0.992 / 0.986 |
| `image-f` | 0.652 / 0.917 | 0.953 / 0.972 |
| `image-g` | 0.900 / 0.917 | 0.842 / 0.879 |
| `image-h` | 0.961 / 0.962 | 0.825 / 0.829 |
| `image-i` | 0.985 / 0.983 | 0.985 / 0.988 |
| `image-j` | 0.932 / 0.932 | 0.967 / 0.968 |

**读这些数字时要知道的**

- **目前没有一份完全干净的"没见过的图"的成绩。** 留出的十张在封存之前，开发中途在上面跑过两次、看过其中一张的中间记录，成绩可能偏乐观。考完之后又逐图查了原因并据此改了代码，这十张从此算开发用图。要报没见过的图的成绩，需要新图。
- **单张图的波动很大。** 同一张图两次的像素分最多差 0.265（`image-f`），十张里四张相差超过 0.03。0.03 以内的均值差别，一次运行分辨不出来。
- **考试之后的两项改动**（补回没人负责的成片小字、清掉贴图里残留的标签）只用"重放合成阶段"验证过：第一次考试的任务重放后像素分 0.874 → 0.876、文字分 0.934 → 0.953，第二次 0.897 → 0.898、0.944 → 0.946，21 张开发用图 0.914 → 0.914、0.980 → 0.975（文字分的下降是评分读字的波动，幻灯片里的文本框与改动前逐个相同）。没有用现在的代码把十张图从头再考一次。
- **全新机器上只跑了两张图**：`aaai23_align` 0.930（演练机 0.924）；`image3` 两次 0.781 和 0.863，低于演练机同一天的 0.884，原因没有完全查清（部署说明第 6 节"从 `main` 全新部署"）。
- 稳定的缺陷：网页截图里的小字、竖排文字、公式里的单个字母（`η` 读成 `n`）、雷达图和折线图这类数据图表。完整的清单在部署说明第 7 节。

## 用时和成本

默认设置（`gpt-6-luna`、推理强度 `medium`）下的实测：

| | 数值 |
| --- | --- |
| 单张图用时 | 简单的约 5 分钟，复杂的约 12 到 20 分钟 |
| 六张图放在同一任务 | 20 分钟，$2.03 |
| 21 张图放在同一任务 | 66 到 78 分钟，$8.70 |
| 平均每张成本 | $0.34 到 $0.41 |
| 一张图的任务目录 | 约 1 到 1.4 GB；只留 `delivery/` 的话每张几 MB |
| 同一张图重跑的分数差 | 0.05 到 0.1 |

用时长且波动大，接口必须做成异步。上线后建议一张图一个任务：同一任务里一张图失败会连带其他图。

## 目录

| 路径 | 内容 |
| --- | --- |
| `deploy/standalone/` | 集群外的搭建和启动脚本、依赖锁、`run_job.sh` |
| `full_recovery/` | 流程调度、模型网关、合成。新功能的默认落点 |
| `run_shapes.py`、`src/`、`png2pptx/` | 图形分支 |
| `backends/reference/`、`third_party/arrow_geometry/` | 文字和箭头后端，**冻结，不直接改** |
| `deploy/sam/`、`deploy/sensenova/` | SAM3 和 SenseNova 的服务与第三方源码，**冻结** |
| `images_edits_adapter/`、`chat_to_messages_adapter/` | 图片模型和 `/messages` 风格模型的转接层 |
| `scripts/` | 任务准备、自检、评分、成本统计、全量测试 |
| `tests/`、`tests_text_backend/` | 测试 |
| `provenance/` | 原作者交接时的来源和校验记录，只读 |
| `.runtime/`、`weights/` | 不进 git，按上面第 1 步下载 |

完整的分区和规则见 [ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md) 第 2 节。

## 开发

```bash
bash scripts/check_suite.sh    # 全量测试，约 4 分钟，不需要 GPU 和模型
```

返回 0 才算通过。它对照 `tests/known_failures.txt` 里的 5 条已知失败，只报新增的失败。仓库没有配置 CI，合并前请手工跑一次。

## 来源

代码由原作者于 2026-11-19 交接，原目录为集群上的 `png2pptx_geometry`。之后为了在原集群之外部署所做的改动列在部署说明第 8 节；2026-11-29 合入 `main` 的结构治理（拆分长文件和长函数、补类型注解）记录在 ARCHITECTURE.zh-CN.md。
