# 第一部分正式输出索引

以研究环境的 `outputs/` 为根目录。下表由 2026-12-18 的正式索引提取，列出相对目录、文件名和脚本依赖。只发布文件结构，未发布任何结果文件、个体标识、内部路径、时间戳或数据哈希。各项检查范围见[验收说明](phase1_audit.md)。

## 按研究问题定位

| 目的 | 入口 |
|---|---|
| 核对 34 组食物的筛选过程 | Step 09 的 `multi_organ_food_evidence.csv` 和 `multi_organ_signature_foods.csv` |
| 查评分组成与等级阈值 | 肝脏 Step 10e 的 `liver_primary_rules.json`，其他器官各自的 `rules.json` |
| 查评分分布 | 肝脏 Step 10f 的 `liver_score_distribution.csv` 和七器官 `score_distributions.csv` |
| 查对应器官的关联 | Step 10h 的 `model2_summary.csv`、`model1_summary.csv`、`pooled.csv` 和 `groups.csv` |

Step 09 在临时目录调用 Step 08，读取各器官 Step 03、04、05 和 07 的候选、聚类、排名及投票证据。独立 Step 08 目录不作为验收条件。肝脏使用 Step 07 的 metadata_v2 修复版。Step 10h 读取肝脏 Step 10g 的 pooled、groups 与其余七器官的 all_pooled、all_groups 四张表。

## 评分开发样本

| 器官 | 入选食物 | 计分项 | 关联样本量 | 用途 |
|---|---:|---:|---:|---|
| 肝脏 | 10 | 7 | 18,448 | 主评分 |
| 脂肪组织 | 9 | 5 | 18,302 | 主评分 |
| 胰腺 | 10 | 7 | 18,448 | 主评分 |
| 肾脏 | 9 | 6 | 18,448 | 主评分 |
| 肠道 | 9 | 6 | 18,302 | 主评分 |
| 肌肉 | 8 | 1 | 18,448 | 单项指标 |
| 动脉 | 8 | 5 | 18,448 | 主评分 |
| 免疫系统 | 9 | 5 | 18,448 | 探索性评分 |

## 路径明细

shared 表示共同队列，seven 为肝脏以外七器官，all 为八器官。02b-reserve 为备用插补集。UKB、mapping、age_gap 分别表示受限原始数据、映射表和年龄差输入。依赖按脚本整理，历史调用仍以审计记录为准。

### shared

**shared.00** · 2 项，依赖 `UKB`

目录 `liver_paper_v2_20260906/00_webq_qc_corrected`

`webq_instance_qc.csv`、`webq_qc_summary.json`

**shared.00b** · 3 项，依赖 `shared.00`

目录 `liver_paper_v2_20260906/00_webq_qc_corrected`

`webq_qc_participants.csv`、`webq_qc_keep_eids.csv`、`00b_webq_anchor_summary.json`

**shared.01** · 2 项，依赖 `shared.00 shared.00b UKB mapping`

目录 `liver_paper_v2_20260906/01_food_206_34_decoded`

`food_groups_34_after_webq_qc.csv`、`step01_extract_206_to_34_summary.json`

**shared.02b** · 7 项，依赖 `liver.02`

目录 `maod_common_covariates_v2_20260910/02b_mice_m20`

`mice_run_metadata.txt`、`mice_completed_dataset_checks.csv`、`covariates_imputed_01.csv.gz`、`covariates_imputed_02.csv.gz`、`covariates_imputed_03.csv.gz`、`covariates_imputed_04.csv.gz`、`covariates_imputed_05.csv.gz`

**shared.02b-reserve** · 15 项，依赖 `liver.02`

目录 `maod_common_covariates_v2_20260910/02b_mice_m20`

`covariates_imputed_06.csv.gz`、`covariates_imputed_07.csv.gz`、`covariates_imputed_08.csv.gz`、`covariates_imputed_09.csv.gz`、`covariates_imputed_10.csv.gz`、`covariates_imputed_11.csv.gz`、`covariates_imputed_12.csv.gz`、`covariates_imputed_13.csv.gz`、`covariates_imputed_14.csv.gz`、`covariates_imputed_15.csv.gz`、`covariates_imputed_16.csv.gz`、`covariates_imputed_17.csv.gz`、`covariates_imputed_18.csv.gz`、`covariates_imputed_19.csv.gz`、`covariates_imputed_20.csv.gz`

### liver

**liver.02** · 3 项，依赖 `shared.01 shared.00b UKB age_gap`

目录 `liver_paper_v2_20260906/02_liver_modeling_table_raw`

`liver_modeling_table_raw_before_mice.csv`、`step02_liver_modeling_table_summary.json`、`liver_covariates_raw_before_mice.csv`

**liver.02c** · 7 项，依赖 `liver.02 shared.02b`

目录 `liver_paper_v2_20260906/02c_liver_modeling_tables_primary_m5`

`liver_modeling_table_imputed_01.csv.gz`、`liver_modeling_table_imputed_02.csv.gz`、`liver_modeling_table_imputed_03.csv.gz`、`liver_modeling_table_imputed_04.csv.gz`、`liver_modeling_table_imputed_05.csv.gz`、`step02c_merge_summary.json`、`liver_mice_merge_checks.csv`

**liver.03** · 8 项，依赖 `liver.02c`

目录 `liver_paper_v2_20260906/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**liver.04** · 6 项，依赖 `liver.03 liver.02c`

目录 `liver_paper_v2_20260906/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**liver.05** · 5 项，依赖 `liver.02c liver.04`

目录 `liver_paper_v2_20260906/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**liver.07** · 9 项，依赖 `liver.02c liver.04 liver.05`

目录 `liver_paper_v2_20260906/07_shap_three_tree_models_mi_metadata_v2`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**liver.10a** · 5 项，依赖 `all.09 liver.03`

目录 `liver_paper_v2_20260906/10a_liver_binary_evidence`

`liver_foods.csv`、`liver_grades.csv`、`liver_pairs.csv`、`liver_review.csv`、`liver_audit.json`

**liver.10b** · 4 项，依赖 `liver.10a`

目录 `liver_paper_v2_20260906/10b_liver_modern_classify`

`liver_classes.csv`、`liver_dual_reference.csv`、`liver_pairs.csv`、`audit.json`

**liver.10c** · 3 项，依赖 `liver.10b`

目录 `liver_paper_v2_20260906/10c_liver_score_draft`

`liver_score_review.csv`、`liver_grade_draft.csv`、`audit.json`

**liver.10d** · 3 项，依赖 `liver.10b liver.10c`

目录 `liver_paper_v2_20260906/10d_liver_rule_review`

`liver_rules.csv`、`liver_grades.csv`、`audit.json`

**liver.10e** · 4 项，依赖 `liver.10d liver.03 liver.02c`

目录 `liver_paper_v2_20260906/10e_liver_primary_rules`

`audit.json`、`liver_primary_rules.json`、`liver_grade_rules.csv`、`liver_components.csv`

**liver.10f** · 4 项，依赖 `liver.10e liver.02c`

目录 `liver_paper_v2_20260906/10f_liver_primary_score`

`audit.json`、`liver_primary_scores.csv.gz`、`liver_score_distribution.csv`、`liver_component_checks.csv`

**liver.10g** · 4 项，依赖 `liver.10e liver.10f liver.02c`

目录 `liver_paper_v2_20260906/10g_liver_association`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### adipose

**adipose.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `adipose_paper_v2_20260910/02_adipose_modeling_table_raw`

`adipose_modeling_table_raw_before_mice.csv.gz`、`step02_adipose_raw_summary.json`

**adipose.02c** · 7 项，依赖 `adipose.02 shared.02b`

目录 `adipose_paper_v2_20260910/02c_adipose_modeling_tables_primary_m5`

`adipose_modeling_table_imputed_01.csv.gz`、`adipose_modeling_table_imputed_02.csv.gz`、`adipose_modeling_table_imputed_03.csv.gz`、`adipose_modeling_table_imputed_04.csv.gz`、`adipose_modeling_table_imputed_05.csv.gz`、`step02c_adipose_merge_summary.json`、`adipose_mice_merge_checks.csv`

**adipose.03** · 8 项，依赖 `adipose.02c`

目录 `adipose_paper_v2_20260910/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**adipose.04** · 6 项，依赖 `adipose.03 adipose.02c`

目录 `adipose_paper_v2_20260910/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**adipose.05** · 5 项，依赖 `adipose.02c adipose.04`

目录 `adipose_paper_v2_20260910/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**adipose.07** · 9 项，依赖 `adipose.02c adipose.04 adipose.05`

目录 `adipose_paper_v2_20260910/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**adipose.10a** · 4 项，依赖 `all.09 adipose.03`

目录 `multi_organ_10abcd_review_v1/adipose/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**adipose.10b** · 2 项，依赖 `adipose.10a`

目录 `multi_organ_10abcd_review_v1/adipose/10b`

`classes.csv`、`dual_reference.csv`

**adipose.10c** · 2 项，依赖 `adipose.10b`

目录 `multi_organ_10abcd_review_v1/adipose/10c`

`score_review.csv`、`grade_draft.csv`

**adipose.10d** · 3 项，依赖 `adipose.10b adipose.10c`

目录 `multi_organ_10abcd_review_v1/adipose/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**adipose.10e** · 5 项，依赖 `adipose.10d adipose.03 adipose.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/adipose`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**adipose.10f** · 4 项，依赖 `adipose.10e adipose.02c seven.10e`

目录 `multi_organ_10f_scores_v1/adipose`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**adipose.10g** · 4 项，依赖 `adipose.10e adipose.10f adipose.02c seven.10f`

目录 `multi_organ_10g_association_v1/adipose`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### pancreas

**pancreas.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `pancreas_paper_v2_20260912/02_pancreas_modeling_table_raw`

`pancreas_modeling_table_raw_before_mice.csv.gz`、`step02_pancreas_raw_summary.json`

**pancreas.02c** · 7 项，依赖 `pancreas.02 shared.02b`

目录 `pancreas_paper_v2_20260912/02c_pancreas_modeling_tables_primary_m5`

`pancreas_modeling_table_imputed_01.csv.gz`、`pancreas_modeling_table_imputed_02.csv.gz`、`pancreas_modeling_table_imputed_03.csv.gz`、`pancreas_modeling_table_imputed_04.csv.gz`、`pancreas_modeling_table_imputed_05.csv.gz`、`step02c_pancreas_merge_summary.json`、`pancreas_mice_merge_checks.csv`

**pancreas.03** · 8 项，依赖 `pancreas.02c`

目录 `pancreas_paper_v2_20260912/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**pancreas.04** · 6 项，依赖 `pancreas.03 pancreas.02c`

目录 `pancreas_paper_v2_20260912/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**pancreas.05** · 5 项，依赖 `pancreas.02c pancreas.04`

目录 `pancreas_paper_v2_20260912/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**pancreas.07** · 9 项，依赖 `pancreas.02c pancreas.04 pancreas.05`

目录 `pancreas_paper_v2_20260912/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**pancreas.10a** · 4 项，依赖 `all.09 pancreas.03`

目录 `multi_organ_10abcd_review_v1/pancreas/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**pancreas.10b** · 2 项，依赖 `pancreas.10a`

目录 `multi_organ_10abcd_review_v1/pancreas/10b`

`classes.csv`、`dual_reference.csv`

**pancreas.10c** · 2 项，依赖 `pancreas.10b`

目录 `multi_organ_10abcd_review_v1/pancreas/10c`

`score_review.csv`、`grade_draft.csv`

**pancreas.10d** · 3 项，依赖 `pancreas.10b pancreas.10c`

目录 `multi_organ_10abcd_review_v1/pancreas/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**pancreas.10e** · 5 项，依赖 `pancreas.10d pancreas.03 pancreas.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/pancreas`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**pancreas.10f** · 4 项，依赖 `pancreas.10e pancreas.02c seven.10e`

目录 `multi_organ_10f_scores_v1/pancreas`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**pancreas.10g** · 4 项，依赖 `pancreas.10e pancreas.10f pancreas.02c seven.10f`

目录 `multi_organ_10g_association_v1/pancreas`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### kidney

**kidney.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `kidney_paper_v2_20260913/02_kidney_modeling_table_raw`

`kidney_modeling_table_raw_before_mice.csv.gz`、`step02_kidney_raw_summary.json`

**kidney.02c** · 7 项，依赖 `kidney.02 shared.02b`

目录 `kidney_paper_v2_20260913/02c_kidney_modeling_tables_primary_m5`

`kidney_modeling_table_imputed_01.csv.gz`、`kidney_modeling_table_imputed_02.csv.gz`、`kidney_modeling_table_imputed_03.csv.gz`、`kidney_modeling_table_imputed_04.csv.gz`、`kidney_modeling_table_imputed_05.csv.gz`、`step02c_kidney_merge_summary.json`、`kidney_mice_merge_checks.csv`

**kidney.03** · 8 项，依赖 `kidney.02c`

目录 `kidney_paper_v2_20260913/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**kidney.04** · 6 项，依赖 `kidney.03 kidney.02c`

目录 `kidney_paper_v2_20260913/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**kidney.05** · 5 项，依赖 `kidney.02c kidney.04`

目录 `kidney_paper_v2_20260913/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**kidney.07** · 9 项，依赖 `kidney.02c kidney.04 kidney.05`

目录 `kidney_paper_v2_20260913/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**kidney.10a** · 4 项，依赖 `all.09 kidney.03`

目录 `multi_organ_10abcd_review_v1/kidney/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**kidney.10b** · 2 项，依赖 `kidney.10a`

目录 `multi_organ_10abcd_review_v1/kidney/10b`

`classes.csv`、`dual_reference.csv`

**kidney.10c** · 2 项，依赖 `kidney.10b`

目录 `multi_organ_10abcd_review_v1/kidney/10c`

`score_review.csv`、`grade_draft.csv`

**kidney.10d** · 3 项，依赖 `kidney.10b kidney.10c`

目录 `multi_organ_10abcd_review_v1/kidney/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**kidney.10e** · 5 项，依赖 `kidney.10d kidney.03 kidney.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/kidney`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**kidney.10f** · 4 项，依赖 `kidney.10e kidney.02c seven.10e`

目录 `multi_organ_10f_scores_v1/kidney`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**kidney.10g** · 4 项，依赖 `kidney.10e kidney.10f kidney.02c seven.10f`

目录 `multi_organ_10g_association_v1/kidney`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### intestine

**intestine.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `intestine_paper_v2_20260914/02_intestine_modeling_table_raw`

`intestine_modeling_table_raw_before_mice.csv.gz`、`step02_intestine_raw_summary.json`

**intestine.02c** · 7 项，依赖 `intestine.02 shared.02b`

目录 `intestine_paper_v2_20260914/02c_intestine_modeling_tables_primary_m5`

`intestine_modeling_table_imputed_01.csv.gz`、`intestine_modeling_table_imputed_02.csv.gz`、`intestine_modeling_table_imputed_03.csv.gz`、`intestine_modeling_table_imputed_04.csv.gz`、`intestine_modeling_table_imputed_05.csv.gz`、`step02c_intestine_merge_summary.json`、`intestine_mice_merge_checks.csv`

**intestine.03** · 8 项，依赖 `intestine.02c`

目录 `intestine_paper_v2_20260914/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**intestine.04** · 6 项，依赖 `intestine.03 intestine.02c`

目录 `intestine_paper_v2_20260914/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**intestine.05** · 5 项，依赖 `intestine.02c intestine.04`

目录 `intestine_paper_v2_20260914/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**intestine.07** · 9 项，依赖 `intestine.02c intestine.04 intestine.05`

目录 `intestine_paper_v2_20260914/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**intestine.10a** · 4 项，依赖 `all.09 intestine.03`

目录 `multi_organ_10abcd_review_v1/intestine/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**intestine.10b** · 2 项，依赖 `intestine.10a`

目录 `multi_organ_10abcd_review_v1/intestine/10b`

`classes.csv`、`dual_reference.csv`

**intestine.10c** · 2 项，依赖 `intestine.10b`

目录 `multi_organ_10abcd_review_v1/intestine/10c`

`score_review.csv`、`grade_draft.csv`

**intestine.10d** · 3 项，依赖 `intestine.10b intestine.10c`

目录 `multi_organ_10abcd_review_v1/intestine/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**intestine.10e** · 5 项，依赖 `intestine.10d intestine.03 intestine.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/intestine`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**intestine.10f** · 4 项，依赖 `intestine.10e intestine.02c seven.10e`

目录 `multi_organ_10f_scores_v1/intestine`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**intestine.10g** · 4 项，依赖 `intestine.10e intestine.10f intestine.02c seven.10f`

目录 `multi_organ_10g_association_v1/intestine`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### muscle

**muscle.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `muscle_paper_v2_20260914/02_muscle_modeling_table_raw`

`muscle_modeling_table_raw_before_mice.csv.gz`、`step02_muscle_raw_summary.json`

**muscle.02c** · 7 项，依赖 `muscle.02 shared.02b`

目录 `muscle_paper_v2_20260914/02c_muscle_modeling_tables_primary_m5`

`muscle_modeling_table_imputed_01.csv.gz`、`muscle_modeling_table_imputed_02.csv.gz`、`muscle_modeling_table_imputed_03.csv.gz`、`muscle_modeling_table_imputed_04.csv.gz`、`muscle_modeling_table_imputed_05.csv.gz`、`step02c_muscle_merge_summary.json`、`muscle_mice_merge_checks.csv`

**muscle.03** · 8 项，依赖 `muscle.02c`

目录 `muscle_paper_v2_20260914/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**muscle.04** · 6 项，依赖 `muscle.03 muscle.02c`

目录 `muscle_paper_v2_20260914/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**muscle.05** · 5 项，依赖 `muscle.02c muscle.04`

目录 `muscle_paper_v2_20260914/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**muscle.07** · 9 项，依赖 `muscle.02c muscle.04 muscle.05`

目录 `muscle_paper_v2_20260914/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**muscle.10a** · 4 项，依赖 `all.09 muscle.03`

目录 `multi_organ_10abcd_review_v1/muscle/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**muscle.10b** · 2 项，依赖 `muscle.10a`

目录 `multi_organ_10abcd_review_v1/muscle/10b`

`classes.csv`、`dual_reference.csv`

**muscle.10c** · 2 项，依赖 `muscle.10b`

目录 `multi_organ_10abcd_review_v1/muscle/10c`

`score_review.csv`、`grade_draft.csv`

**muscle.10d** · 3 项，依赖 `muscle.10b muscle.10c`

目录 `multi_organ_10abcd_review_v1/muscle/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**muscle.10e** · 5 项，依赖 `muscle.10d muscle.03 muscle.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/muscle`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**muscle.10f** · 4 项，依赖 `muscle.10e muscle.02c seven.10e`

目录 `multi_organ_10f_scores_v1/muscle`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**muscle.10g** · 4 项，依赖 `muscle.10e muscle.10f muscle.02c seven.10f`

目录 `multi_organ_10g_association_v1/muscle`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### artery

**artery.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `artery_paper_v2_20260915/02_artery_modeling_table_raw`

`artery_modeling_table_raw_before_mice.csv.gz`、`step02_artery_raw_summary.json`

**artery.02c** · 7 项，依赖 `artery.02 shared.02b`

目录 `artery_paper_v2_20260915/02c_artery_modeling_tables_primary_m5`

`artery_modeling_table_imputed_01.csv.gz`、`artery_modeling_table_imputed_02.csv.gz`、`artery_modeling_table_imputed_03.csv.gz`、`artery_modeling_table_imputed_04.csv.gz`、`artery_modeling_table_imputed_05.csv.gz`、`step02c_artery_merge_summary.json`、`artery_mice_merge_checks.csv`

**artery.03** · 8 项，依赖 `artery.02c`

目录 `artery_paper_v2_20260915/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**artery.04** · 6 项，依赖 `artery.03 artery.02c`

目录 `artery_paper_v2_20260915/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**artery.05** · 5 项，依赖 `artery.02c artery.04`

目录 `artery_paper_v2_20260915/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**artery.07** · 9 项，依赖 `artery.02c artery.04 artery.05`

目录 `artery_paper_v2_20260915/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**artery.10a** · 4 项，依赖 `all.09 artery.03`

目录 `multi_organ_10abcd_review_v1/artery/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**artery.10b** · 2 项，依赖 `artery.10a`

目录 `multi_organ_10abcd_review_v1/artery/10b`

`classes.csv`、`dual_reference.csv`

**artery.10c** · 2 项，依赖 `artery.10b`

目录 `multi_organ_10abcd_review_v1/artery/10c`

`score_review.csv`、`grade_draft.csv`

**artery.10d** · 3 项，依赖 `artery.10b artery.10c`

目录 `multi_organ_10abcd_review_v1/artery/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**artery.10e** · 5 项，依赖 `artery.10d artery.03 artery.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/artery`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**artery.10f** · 4 项，依赖 `artery.10e artery.02c seven.10e`

目录 `multi_organ_10f_scores_v1/artery`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**artery.10g** · 4 项，依赖 `artery.10e artery.10f artery.02c seven.10f`

目录 `multi_organ_10g_association_v1/artery`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### immune

**immune.02** · 2 项，依赖 `shared.01 liver.02 age_gap`

目录 `immune_paper_v2_20260915/02_immune_modeling_table_raw`

`immune_modeling_table_raw_before_mice.csv.gz`、`step02_immune_raw_summary.json`

**immune.02c** · 7 项，依赖 `immune.02 shared.02b`

目录 `immune_paper_v2_20260915/02c_immune_modeling_tables_primary_m5`

`immune_modeling_table_imputed_01.csv.gz`、`immune_modeling_table_imputed_02.csv.gz`、`immune_modeling_table_imputed_03.csv.gz`、`immune_modeling_table_imputed_04.csv.gz`、`immune_modeling_table_imputed_05.csv.gz`、`step02c_immune_merge_summary.json`、`immune_mice_merge_checks.csv`

**immune.03** · 8 项，依赖 `immune.02c`

目录 `immune_paper_v2_20260915/03_food_wide_association_mi_scheme_c_v2`

`step03_food_wide_association_mi_summary.json`、`food_group_level_definitions.csv`、`food_wide_pairwise_per_imputation.csv.gz`、`food_wide_pairwise_rubin_pooled.csv`、`food_wide_rcs_per_imputation.csv.gz`、`food_wide_rcs_rubin_pooled.csv`、`food_wide_model2_candidates.csv`、`food_wide_skipped_tests.csv`

**immune.04** · 6 项，依赖 `immune.03 immune.02c`

目录 `immune_paper_v2_20260915/04_spearman_hierarchical_scheme_c`

`step04_spearman_hierarchical_summary.json`、`modeling_spearman_selected_food_groups.csv`、`spearman_candidate_clusters.csv`、`spearman_candidate_pairwise.csv`、`spearman_candidate_correlation.csv`、`spearman_complete_linkage.csv`

**immune.05** · 5 项，依赖 `immune.02c immune.04`

目录 `immune_paper_v2_20260915/05_residualize_lightgbm_rank_mi`

`step05_residualize_lightgbm_mi_summary.json`、`lightgbm_cv_fold_assignment.csv.gz`、`lightgbm_feature_importance_mi_averaged.csv`、`lightgbm_oof_predictions_mi.csv.gz`、`lightgbm_cv_metrics_pooled_prediction.csv`

**immune.07** · 9 项，依赖 `immune.02c immune.04 immune.05`

目录 `immune_paper_v2_20260915/07_shap_three_tree_models_mi`

`step07_shap_three_tree_models_mi_summary.json`、`shap_three_model_vote.csv`、`lightgbm_paper_style_gain_split_shap_ensemble.csv`、`shap_tree_models_cv_metrics.csv`、`shap_tree_models_oof_predictions.csv.gz`、`shap_ranking_by_tree_model.csv`、`shap_top10_by_tree_model.csv`、`shap_importance_per_imputation.csv`、`shap_importance_per_imputation_fold.csv.gz`

**immune.10a** · 4 项，依赖 `all.09 immune.03`

目录 `multi_organ_10abcd_review_v1/immune/10a`

`foods.csv`、`grades.csv`、`pairs.csv`、`review.csv`

**immune.10b** · 2 项，依赖 `immune.10a`

目录 `multi_organ_10abcd_review_v1/immune/10b`

`classes.csv`、`dual_reference.csv`

**immune.10c** · 2 项，依赖 `immune.10b`

目录 `multi_organ_10abcd_review_v1/immune/10c`

`score_review.csv`、`grade_draft.csv`

**immune.10d** · 3 项，依赖 `immune.10b immune.10c`

目录 `multi_organ_10abcd_review_v1/immune/10d`

`rules.csv`、`grades.csv`、`alternatives.csv`

**immune.10e** · 5 项，依赖 `immune.10d immune.03 immune.02c seven.10abcd`

目录 `multi_organ_10e_rules_v1/immune`

`audit.json`、`rules.json`、`grade_rules.csv`、`components.csv`、`decisions.csv`

**immune.10f** · 4 项，依赖 `immune.10e immune.02c seven.10e`

目录 `multi_organ_10f_scores_v1/immune`

`audit.json`、`scores.csv.gz`、`score_distribution.csv`、`component_checks.csv`

**immune.10g** · 4 项，依赖 `immune.10e immune.10f immune.02c seven.10f`

目录 `multi_organ_10g_association_v1/immune`

`audit.json`、`per_imputation.csv`、`pooled.csv`、`groups.csv`

### all

**all.09** · 7 项，依赖 `liver.08 adipose.08 pancreas.08 kidney.08 intestine.08 muscle.08 artery.08 immune.08`

目录 `multi_organ_summary_20261212`

`multi_organ_food_evidence.csv`、`multi_organ_signature_foods.csv`、`multi_organ_counts.csv`、`food_rank_heatmap_scores.csv`、`food_rank_heatmap.pdf`、`food_rank_heatmap.svg`、`food_rank_heatmap.png`

### seven

**seven.10abcd** · 5 项，依赖 `adipose.10d pancreas.10d kidney.10d intestine.10d muscle.10d artery.10d immune.10d`

目录 `multi_organ_10abcd_review_v1`

`audit.json`、`organ_counts.csv`、`all_food_review.csv`、`all_grade_evidence.csv`、`review.tsv`

**seven.10e** · 5 项，依赖 `adipose.10e pancreas.10e kidney.10e intestine.10e muscle.10e artery.10e immune.10e`

目录 `multi_organ_10e_rules_v1`

`audit.json`、`organ_counts.csv`、`all_components.csv`、`all_grade_rules.csv`、`all_decisions.csv`

**seven.10f** · 5 项，依赖 `adipose.10f pancreas.10f kidney.10f intestine.10f muscle.10f artery.10f immune.10f`

目录 `multi_organ_10f_scores_v1`

`audit.json`、`seven_organ_scores.csv.gz`、`score_summary.csv`、`score_distributions.csv`、`component_checks.csv`

**seven.10g** · 4 项，依赖 `adipose.10g pancreas.10g kidney.10g intestine.10g muscle.10g artery.10g immune.10g`

目录 `multi_organ_10g_association_v1`

`audit.json`、`all_pooled.csv`、`all_groups.csv`、`model2_main.csv`

### all

**all.10h** · 6 项，依赖 `liver.10g seven.10g`

目录 `eight_organ_10h_summary_v1`

`audit.json`、`model1_summary.csv`、`model2_summary.csv`、`pooled.csv`、`groups.csv`、`key_estimates.csv`
