# 开发守则

给在这个仓库里写代码的人和自动化开发者。结构和分区见 [ARCHITECTURE.zh-CN.md](ARCHITECTURE.zh-CN.md)。

## 动手之前

1. 在 ARCHITECTURE.zh-CN.md 第 2 节确认你要改的文件属于哪个分区。**冻结区不改。**
2. 新功能默认写在 `full_recovery/` 的新模块里，一个模块一件事，文件名用所属分组的前缀
   （`text_`、`source_`、`choice_`、`duplicate_`、`image_`、`arrow_`、`compose_`、`api_`、`request_`，
   各组的职责见 ARCHITECTURE.zh-CN.md 第 4 节）。从定义名字的模块直接导入，不经过再导出。
3. 需要改变冻结后端的行为时，照 `full_recovery/arrow_renderer_probe.py` 的做法：
   写一个 `install(...)`，由准备阶段在**任务副本**上打补丁。

## 环境

```bash
export PATH=/opt/shape-cpu/bin:$PATH      # 或 $PNG2PPTX_CPU_ENV/bin
scripts/check_suite.sh                     # 全量测试，约 4 分钟；与已知失败清单比对
python -m pytest tests/test_xxx.py -q -p no:cacheprovider   # 单个文件
python -m pytest tests_text_backend -q -p no:cacheprovider  # 文字分支的测试，必须单独一个进程
```

`scripts/check_suite.sh` 返回 0 才算通过。它允许 `tests/known_failures.txt` 里列出的失败，
不允许新增；修好其中一条时把它从清单里删掉。

## 写代码

新代码和被大幅改动的函数遵守：

- 每个函数有类型注解和 docstring，说明做什么、为什么。
- 一行一条语句。不用分号连接语句。
- 不修改传入的参数；配置用 `@dataclass(frozen=True)`。
- 用 `logging.getLogger(__name__)`，不用 `print`。
- 捕获具体的异常类型。
- 文件不超过 400 行。超过就拆。
- 阈值和上限写成模块顶部的具名常量，旁边一行注释说明它的含义和单位。

排版不用手调：改完运行 `../tools-venv/bin/python scripts/normalize.py <文件>`，
它只在语法树不变时写回。`scripts/check_suite.sh` 在装了格式化工具时会检查排版。

旧函数大多没有类型注解和 docstring，很多很长。改旧函数时只动必要的行，
不要顺手重写整个函数：那会让差异无法审阅，也会让并行的改动互相冲突。
分解长函数是单独的工作，按 ARCHITECTURE.zh-CN.md 第 6 节的顺序进行。
搬移顶层定义用 `scripts/move_definitions.py`（原样搬、自动补导入、原模块保留再导出）。

## 写测试

- 先写失败的测试，确认它因为功能缺失而失败，再实现。
- 一个测试文件对应一个模块，命名 `test_<模块名>.py`。被测模块在文字分支进程里运行
  （导入 `shape_integration.texts` 的新模块）就放 `tests_text_backend/`，其余放 `tests/`。
- **测试文件不改 `sys.path`**，导入路径由所在目录的 `conftest.py` 决定（见 ARCHITECTURE.zh-CN.md 第 3 节）。
  `tests/test_architecture.py` 会数改 `sys.path` 的测试文件，这个数只许减少。
- 测试不发真实的模型请求，不依赖任务目录。

## 并行开发时避免冲突

- 一项改动只碰一个分组的文件。跨分组的改动拆成几次提交。
- 不要改这几个所有人都依赖的文件，除非改动本身就是为了它们：
  `full_recovery/handoff.py`、`compose.py`、`prepare.py`、`merge_existing.py`、`text_stage.py`。
  需要在其中加一步时，把逻辑写在自己的新模块里，在这些文件里只加一处调用。
- 不提交任务目录、日志、密钥。密钥只从环境变量或 `PNG2PPTX_API_KEY_FILE` 指向的文件读取。

## 验证

按 ARCHITECTURE.zh-CN.md 第 5 节的表做。汇报时写清楚跑了什么、结果是什么、什么没验证到。
评分工具有波动（同一份幻灯片两次文字评分单张图可差 0.03 以上），
判断一项改动要看具体变了什么，不能只看均值。
