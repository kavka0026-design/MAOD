# 脚本与输出索引

以服务器项目目录下的 `outputs/` 为基准。原结果就地保留，审计 JSON 中记录了路径和文件哈希。不要为了整理目录而移动、删除或覆盖它们。

| 步骤 | 输入与操作 | 结果位置或主要文件 |
|---|---|---|
| 00 | 运行 `00_webq_participant_qc.py`，根据问卷时长、饮食变化、性别和能量摄入做质控 | `00_webq_qc_corrected/` 下的参与者表、保留名单、问卷实例表和 `webq_qc_summary.json` |
| 00b | 运行 `00b_add_webq_anchor.py`，取有效实例中最后一次完成日期，检查日期缺失 | 同目录更新参与者表和保留名单，写入 `00b_webq_anchor_summary.json` |
| 01 | 使用保留名单、实例、映射表与原始饮食文件，将 206 项聚合成 34 组 | `01_food_206_34_decoded/` 下的食物表和 `step01_extract_206_to_34_summary.json` |
| 02、02b、02c | 构建原始表，R mice 生成 20 套共同协变量插补，合并前 5 套 | 各器官 02c_*_modeling_tables_primary_m5 |
| 03–04 | Model 2 离散比较或 RCS 非线性名义 P 小于 0.05，Spearman 完全连接去冗余 | 03_food_wide_association_mi_scheme_c_v2、04_spearman_hierarchical_scheme_c |
| 05、07 | 折内残差化、LightGBM 排序和三模型 SHAP | 05_residualize_lightgbm_rank_mi、07_shap_three_tree_models_mi。肝脏汇总使用带 _metadata_v2 后缀的副本 |
| 08–09 | gain 前十且三模型 SHAP 前十至少两票 | multi_organ_summary_20261212/multi_organ_signature_foods.csv |
| 10a–d | Model 2 等级效应、分类、草案及方向复核 | 肝脏依次用 binary_evidence、modern_classify、score_draft、rule_review。其余用 10abcd_multi_organ.py，输出 multi_organ_10abcd_review_v1 |
| 10e–f | 冻结等权 0/1 规则并计算个体分值，缺失不填零 | 肝脏 10e_liver_primary_rules、10f_liver_primary_score。其余 multi_organ_10e_rules_v1、multi_organ_10f_scores_v1 |
| 10g | 5 套回归并 Rubin 合并 | 肝脏 10g_liver_association/pooled.csv，其余 multi_organ_10g_association_v1/all_pooled.csv |
| 10h | 八器官对应关联归档 | eight_organ_10h_summary_v1 下 model1_summary.csv、model2_summary.csv、groups.csv、pooled.csv、key_estimates.csv、audit.json |

## WebQ 队列核对（2026-12-18）

Step 00 与 00b 的摘要均记录保留 185,031 人。Step 01 使用该名单，因缺少必要数据源排除 5 人，得到 185,026 人的食物表。Step 02 肝脏建模使用同一质控表。Step 00b 和 Step 02 的摘要均明确未按痴呆史排除。带有 prevalent_dementia_qc 的历史脚本不属于这条流程。

复现时给 Step 00 的 `--out-dir` 指定新目录。Step 00b 的 `--qc-dir` 指向该目录，它会读取 `webq_instance_qc.csv` 并重写 `webq_qc_participants.csv` 和 `webq_qc_keep_eids.csv`。请保留历史运行目录原样。

## 运行与核对

- 使用 Python 3.9 及 R 的 mice。已记录的 Python 包有 numpy 1.23.5、pandas 1.5.3、scikit-learn 1.2.2、lightgbm 3.3.5、xgboost 2.0.3、shap 0.49.1，另需 scipy、matplotlib、openpyxl。版本来自既有运行记录，未作完整环境锁定。
- Git 副本将个人绝对路径改为当前用户主目录下的 MAOD。Step 00、01 和 02_build_liver_modeling_table_v2.py 需显式传入 `--ukb-files`，两条路径用英文逗号分隔。参数用 `python 脚本名 --help` 检查。保留旧编号，不补造 Step 06。
- 本地 03_food_wide_association_mi.py 含 --organ。服务器同名脚本仅用于肝脏，多器官版本为 `03_food_wide_association_mi_multi_organ.py`，与仓库脚本的 main 函数有差异。先核对哈希和参数，禁止整目录覆盖部署。07 校验 05 的 SHA256，09 默认在同一目录找 08。
- 在服务器运行 tools/inventory.py 可生成目录清单和脚本哈希。仅检查存在性，不读取分析数据。目录差异先查日志和 audit.json，尤其是历史肝脏目录。
- 每次新运行记录 Git 提交号、执行脚本 SHA256、参数、输入批次、输出目录及验收标志。保留在服务器的运行记录中。首次归档提交号不能代替历史运行版本。
