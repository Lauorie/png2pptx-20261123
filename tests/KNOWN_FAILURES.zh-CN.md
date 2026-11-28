# 已知失败的测试

`tests/known_failures.txt` 是 `scripts/check_suite.sh` 用来比对的清单，只许减少。
下面是每一条在 2026-11-28 的失败原因。它们在交接时就失败，都属于"测试与代码对不上"：
要判断该改测试还是该改代码，得知道当时的设计意图，所以没有动。修好一条就从两个文件里各删一行。

| 测试 | 现象 | 判断 |
| --- | --- | --- |
| `test_occlusion_paint_dependencies.py`（整个文件） | 导入 `styling.occlusion.paint_dependencies`，仓库里没有这个名字 | 被测函数不在本仓库，测试无法运行 |
| `test_critic_protocol::test_extra_fields_with_decision_conflict_require_images` | 断言与评审协议的现行行为不符 | 测试落后于协议 |
| `test_critic_recovery`（3 条） | 重试预算、提示内容与现行实现不符 | 测试落后于实现 |
| `test_fitting_light::test_critic_receives_the_same_registered_peer_ownership_as_observer` | 同上 | 测试落后于实现 |
| `test_fitting_local::test_original_4_8_16_point_clauses_are_unchanged` | 比对提示词原文，提示词已改 | 测试钉住了已变更的文字 |
| `test_generalized_composition::test_source_locked_internal_lines_are_owned_even_without_any_shape_competitor` | 期望图片内部的一条箭头线被丢弃，实际没有丢 | **需要负责人判断。** `image_line_scope.resolve` 认定这条线属于图片内部，凭据里写着 `removed: true`；但 `choice_apply.apply_choices` 有一条明文规则：候选全是箭头分支的对象时一律保留（注释：合成阶段对已交付的箭头分支没有第二次删除权）。结果是凭据说删了、实际没删。要么测试落后于这条规则，要么规则漏了"图片已经画出这条线"的情形；两种都说得通，我没有改 |
| `test_generalized_composition::test_source_visible_face_boundary_prevents_pattern_occlusion` | 两个互相重叠的不透明方框，期望层级 back < front，实际没有得到任何先后关系，顺序就是输入顺序（front、ticks、back） | **可能是真缺口，需要负责人判断。** 测试要求出现来源为 `source_visible_face_boundary` 的边，而这个名字在整个代码库里不存在（现有的来源只有 `contains`、`opaque_internal_contains`、`source_visible_frame_order`、`divider_follows_observed_face_order`、`attached_line_behind_opaque_node`）。相近的 `source_visible_frame_order` 在这个输入上没有产出边。治理前的提交 `cb89c22` 上结果相同，不是重构引入的。原图里 front 的边框明显压在 back 上，按输入顺序画会把 back 盖在上面 |
| `test_integration::test_frozen_13_unique_inputs` | 期望 13 张冻结输入，找到 0 张 | 依赖交接时没有带过来的数据 |
| `test_normalized_coordinates::test_recrop_then_refine_uses_normalized_wire_and_pixel_critic_images` | 期望 `accepted_by_model`，得到 `unresolved` | 测试落后于实现 |
| `test_representation_receipts::test_wholly_delegated_observation_survives_history_and_empty_scene` | 断言不成立 | **需要负责人判断。** 测试期望角色为 connection 的观测整体委托给箭头分支；现行代码没有把这个角色委托出去。是测试落后还是委托规则漏了这个角色，要看设计意图 |

标了"需要负责人判断"的三条最值得先看：它们断言的是行为而不是文字，有可能是真缺陷。

其次是评审流程的四条（2026-11-29 重新跑过，现象如下），它们断言的也是行为，我判断不了哪边对：

- `test_critic_protocol::test_extra_fields_with_decision_conflict_require_images` 和 `test_normalized_coordinates::test_recrop_then_refine_…`：期望最终状态 `accepted_by_model`，实际 `unresolved`。
- `test_critic_recovery::test_three_refinements_and_four_observation_attempts_are_independent`：期望修订 3 次，实际 1 次。
- `test_critic_recovery::test_bad_point_table_retry_keeps_geometric_revision_budget`：实际比期望多一次 `check_01`。

如果现行的修订预算和收敛规则是有意改的，这四条改断言即可；如果不是，就是评审环节比设计时更早放弃或多问了一次。

## 查明是测试落后、已改成断言现行规则的

| 测试 | 原因 |
| --- | --- |
| `test_generalized_composition::test_bounded_critic_budget_and_failed_rows_only_correction` | 小预算（8192）现在只用于"少量互不重叠的不透明基本图形"（`styling/model.simple_paint_review`），测试给的目标没有类型和包围盒。改为给出符合条件的目标，并补了"部件重叠时保留完整预算"的反面情形 |
| `test_generalized_composition::test_registered_source_without_competitor_skips_both_revotes_and_generation` | 没有竞争者的已登记图片现在原样移交（`registry_preserved_without_rejudgment`），不再生成自己的裁剪图和编辑凭据。测试要验证的"不询问模型、不调用编辑"仍然成立，改为断言这一点 |
| `test_sam_retry_evidence::test_committed_evidence_is_byte_identical_on_retry` | 输入变了仍然拒绝，只是报错文字改成了"SAM source/model changed"。断言跟上现行文字 |
| `test_second10_repairs::test_editor_json_api_data_uri_and_cache_do_not_repeat_generation` | 图标角色的编辑指令现在明确把箭头当作外部内容（`image_edit.edit_instruction`），不再有"intrinsic arrows"。断言改为现行规则 |
| `test_full_composition::test_invalid_fitted_image_bbox_falls_back_to_valid_source_bbox`（已改名） | `composition_extract.crop_box` 的注释写明：边缘超出源图半个像素以内时夹回并继续使用拟合框，不得回退到另一种比例的检测框。测试改为断言夹回的结果，并补了"超出半个像素则报错"的情形 |

## 已经查明并修好的

- `test_unified_image_assets::test_source_texture_replaces_all_owned_grid_strokes_in_one_commit`（2026-11-28）：
  真缺陷。正好水平或竖直的线，包围盒宽或高为零；把它当矩形问"区域是否覆盖它"时永远得到"否"。
  于是含这种线的图标，评审选择"用图片替换"会被校验拒绝（`all21_g` 的 `icml26_aidata` 里发生过两次）。
  现在 8 处这样的判断都改用 `full_recovery/part_extent.py`：零宽或零高的包围盒按线段算。
