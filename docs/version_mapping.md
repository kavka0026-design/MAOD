# 服务器与 GitHub 脚本版本对应表

核对范围为 Step 02c、03、04、05、07、08。服务器依据为 2026-12-18 清单 `20261218_113514_qrkbnixu` 的 `work/maod_paper_v2_scripts/`，仓库基线为 `c5ef0e5`。本次增加两份肝脏历史副本，正式脚本保持原样。核对使用 SHA256 和静态源码比较，未重新运行分析。快照不能证明每次历史运行使用的脚本版本，也不能反映清点后的服务器变更。

## 正式流程

| 服务器脚本 | 仓库路径 | 服务器 SHA256 前 12 位 | 核对结果 |
|---|---|---|---|
| `02c_merge_organ_with_mice.py` | [scripts/02c_merge_organ_with_mice.py](../scripts/02c_merge_organ_with_mice.py) | `92471635c0c7` | 逐字节一致 |
| `03_food_wide_association_mi_multi_organ.py` | [scripts/03_food_wide_association_mi.py](../scripts/03_food_wide_association_mi.py) | `d359884fa328` | 仅输出路径字典赋值位置不同 |
| `04_spearman_hierarchical_clustering_mi.py` | [scripts/04_spearman_hierarchical_clustering_mi.py](../scripts/04_spearman_hierarchical_clustering_mi.py) | `7b575403f9dc` | 逐字节一致 |
| `05_residualize_lightgbm_rank_mi.py` | [scripts/05_residualize_lightgbm_rank_mi.py](../scripts/05_residualize_lightgbm_rank_mi.py) | `aed7a9cba95d` | 逐字节一致 |
| `07_shap_three_tree_models_mi.py` | [scripts/07_shap_three_tree_models_mi.py](../scripts/07_shap_three_tree_models_mi.py) | `a3191bfe6222` | 逐字节一致 |
| `08_export_organ_integrated_results.py` | [scripts/08_export_organ_integrated_results.py](../scripts/08_export_organ_integrated_results.py) | `cc6bb027de98` | 逐字节一致 |

**Step 03 有同名冲突。** 服务器运行多器官分析时选用带 `_multi_organ` 后缀的脚本。GitHub 通用版 SHA256 前 12 位为 `333670333b80`。仅在内存中对齐 main 内 outputs 赋值顺序后，两者抽象语法树一致。通用版需要 `--organ`，请同时显式指定匹配的 `--score-col`。直接用仓库同名文件覆盖服务器会替换肝脏历史版。

Step 07 复用 Step 05 的分折文件，并检查 Step 05 的完整 SHA256。本次两端均符合脚本内记录的 `aed7a9cba95d995701366c4db8d7d82df666c08022e31c0fbcfd67441b049c8c`。修改 Step 05 后应先复核依赖，再决定是否更新校验值。

## 肝脏历史版本

| 服务器脚本 | 仓库归档路径 | 服务器 SHA256 前 12 位 | 核对结果 |
|---|---|---|---|
| `02c_merge_liver_with_mice.py` | [legacy/02c_merge_liver_with_mice.py](../legacy/02c_merge_liver_with_mice.py) | `2e97fbc9f01d` | 逐字节一致 |
| `03_food_wide_association_mi.py` | [legacy/03_food_wide_association_mi_liver.py](../legacy/03_food_wide_association_mi_liver.py) | `a65ea69424f5` | 逐字节一致 |

- 肝脏 Step 02c 保留最后一次有效 WebQ 日期，指定 14 项协变量，接受 1–20 套插补，遇到缺失结局会停止。通用版固定 5 套，读取 MICE 表中除 eid 外的列，记录缺失结局数，未从原始表保留日期。两版都保留食物缺失。Step 03 模型不使用该日期，随访研究需另核对日期来源。
- 肝脏 Step 03 归档时仅更改文件名。它固定读取 liver 前缀文件，不接受 `--organ`，方向标签和输出元数据也与通用版有差异。按文件名自动比较时，请用本表和哈希区分两个版本。

## 服务器其他脚本

下列文件保留在服务器，本次未归档。相同步骤编号不能作为互换依据。

| 文件 | SHA256 前 12 位 | 与正式流程的区别 |
|---|---|---|
| `03_food_wide_association.py` | `781916a7d011` | 单表输入，无五套插补合并 |
| `04_spearman_candidate_clustering.py` | `76d592dab2d9` | 按阈值连通分量聚类，正式版使用完全连接层次聚类 |
| `05_residualize_and_lightgbm_rank.py` | `40a35dc4320d` | 单表输入，支持按区域分折 |
| `07_shap_three_tree_models.py` | `adcf2a9fd1eb` | 单表输入，自行分折 |
| `08_validate_multiple_ml_methods.py` | `43953a8d843f` | 多方法特征筛选，正式版整合候选、聚类、gain 排名与 SHAP 投票 |

## 配套检查

| 服务器脚本 | 仓库路径 | 服务器 SHA256 前 12 位 | 核对结果 |
|---|---|---|---|
| `audit_step05_inputs.py` | [checks/audit_step05_inputs.py](../checks/audit_step05_inputs.py) | `b8717372cdaf` | 逐字节一致 |
| `repair_liver_step07_metadata.py` | [checks/repair_liver_step07_metadata.py](../checks/repair_liver_step07_metadata.py) | `70848c3397b7` | 逐字节一致 |
| `validate_step03_multi_organ.py` | [checks/validate_step03_multi_organ.py](../checks/validate_step03_multi_organ.py) | `6073aa233cfe` | 逐字节一致 |
| `validate_step04.py` | [checks/validate_step04.py](../checks/validate_step04.py) | `645b271848fb` | 逐字节一致 |
| `validate_step05_multi_organ.py` | [checks/validate_step05_multi_organ.py](../checks/validate_step05_multi_organ.py) | `a629c32b4e84` | 逐字节一致 |
| `validate_step07_multi_organ.py` | [checks/validate_step07_multi_organ.py](../checks/validate_step07_multi_organ.py) | `542e833d69e8` | 逐字节一致 |

## 如何复核

在仓库根目录运行以下命令，读取 Git 已提交文件的完整哈希。服务器上在脚本目录用 `sha256sum 文件名` 比对对应文件。注意 Step 03 的名称映射。

```bash
git status -sb
git ls-files scripts/0{2c,3,4,5,7,8}_*.py legacy/02c_*.py legacy/03_*.py |
while read -r file; do
  printf '%s  ' "$file"
  git show "HEAD:$file" | shasum -a 256
done
```
