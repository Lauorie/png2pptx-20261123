# 已知失败的测试

`tests/known_failures.txt` 是 `scripts/check_suite.sh` 用来比对的清单，只许减少。
下面是每一条在 2026-11-28 的失败原因。它们在交接时就失败，都属于"测试与代码对不上"：
要判断该改测试还是该改代码，得知道当时的设计意图，所以没有动。修好一条就从两个文件里各删一行。

| 测试 | 现象 | 判断 |
| --- | --- | --- |
| `test_occlusion_paint_dependencies.py`（整个文件） | 导入 `styling.occlusion.paint_dependencies`，仓库里没有这个名字 | 被测函数不在本仓库，测试无法运行 |
| `test_critic_recovery::test_identity_context_and_feedback_do_not_leak_coordinate_estimates` | 比对提示内容，提示已改 | 测试钉住了已变更的文字 |
| `test_fitting_light::test_critic_receives_the_same_registered_peer_ownership_as_observer` | 同上 | 测试落后于实现 |
| `test_fitting_local::test_original_4_8_16_point_clauses_are_unchanged` | 比对提示词原文，提示词已改 | 测试钉住了已变更的文字 |
| `test_integration::test_frozen_13_unique_inputs` | 期望 13 张冻结输入，找到 0 张 | 依赖交接时没有带过来的数据 |

## 查明是测试落后、已改成断言现行规则的

| 测试 | 原因 |
| --- | --- |
| `test_generalized_composition::test_bounded_critic_budget_and_failed_rows_only_correction` | 小预算（8192）现在只用于"少量互不重叠的不透明基本图形"（`styling/model.simple_paint_review`），测试给的目标没有类型和包围盒。改为给出符合条件的目标，并补了"部件重叠时保留完整预算"的反面情形 |
| `test_generalized_composition::test_registered_source_without_competitor_skips_both_revotes_and_generation` | 没有竞争者的已登记图片现在原样移交（`registry_preserved_without_rejudgment`），不再生成自己的裁剪图和编辑凭据。测试要验证的"不询问模型、不调用编辑"仍然成立，改为断言这一点 |
| `test_sam_retry_evidence::test_committed_evidence_is_byte_identical_on_retry` | 输入变了仍然拒绝，只是报错文字改成了"SAM source/model changed"。断言跟上现行文字 |
| `test_second10_repairs::test_editor_json_api_data_uri_and_cache_do_not_repeat_generation` | 图标角色的编辑指令现在明确把箭头当作外部内容（`image_edit.edit_instruction`），不再有"intrinsic arrows"。断言改为现行规则 |
| `test_full_composition::test_invalid_fitted_image_bbox_falls_back_to_valid_source_bbox`（已改名） | `composition_extract.crop_box` 的注释写明：边缘超出源图半个像素以内时夹回并继续使用拟合框，不得回退到另一种比例的检测框。测试改为断言夹回的结果，并补了"超出半个像素则报错"的情形 |

| `test_critic_protocol::test_extra_fields_with_decision_conflict_require_images`、`test_critic_recovery`（修订预算 2 条）、`test_normalized_coordinates::test_recrop_then_refine_…` | 同一个根因：第二轮起的评审回复必须带 `revision_effect`（`fitting/critic_schema.py`），主夹具 `FakeRuntime` 早已补上，另外两处手写的夹具没跟上，回复被校验器拒收，重试后耗尽（`check_protocol_exhausted`）。评审环节本身没有变。补全逻辑提成 `test_pipeline.with_revision_effect`，三处共用 |
| `test_generalized_composition::test_source_visible_face_boundary_prevents_pattern_occlusion` | 这项能力存在：`occlusion_paint_order.source_frame_orders`，来源名是 `source_visible_frame_order`。同一对象内部只在矩形之间测量（函数有专门的 `closed_faces` 开关），测试的部件没有给类型，用的也是旧名字。给上类型后得到的正是测试期望的 back < front < ticks |
| `test_representation_receipts::test_wholly_delegated_observation_survives_history_and_empty_scene` | 没有箭头头的连接线只在候选是 `compound_symbol` 时留在形状分支（凭据字段 `compound_connection_scope_eligible`），其他候选才委托给箭头分支。测试恰好用了 `compound_symbol`。它要验证的"整体委托后凭据不丢"换成矩形候选后照常成立 |

## 已经查明并修好的

- `test_unified_image_assets::test_source_texture_replaces_all_owned_grid_strokes_in_one_commit`（2026-11-28）：
  真缺陷。正好水平或竖直的线，包围盒宽或高为零；把它当矩形问"区域是否覆盖它"时永远得到"否"。
  于是含这种线的图标，评审选择"用图片替换"会被校验拒绝（`all21_g` 的 `icml26_aidata` 里发生过两次）。
  现在 8 处这样的判断都改用 `full_recovery/part_extent.py`：零宽或零高的包围盒按线段算。
- `test_generalized_composition::test_source_locked_internal_lines_are_owned_even_without_any_shape_competitor`（2026-11-29）：
  真缺陷，代码内部自相矛盾。`image_line_scope.resolve` 认定一条无箭头头的线完全落在图片保留的源像素里，
  生成"候选全是箭头、保留为空"的决定，凭据写 `removed: true`；而 `choice_apply.apply_choices` 把"候选全是箭头"的决定一律保留，
  于是这个模块从不生效，线在图片里和原生线各画一遍。那条保留规则说的是箭头分支内部没有第二次删除权；
  图片与箭头是分支交叉，现在对 `source_kind == 'image_content'` 的决定放行。
  在 31 张开发图的任务记录里这种凭据一次都没出现过，所以这次修复不改变它们的输出。
