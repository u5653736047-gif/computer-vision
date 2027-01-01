# computer-vision

Licensed under the [MIT License](LICENSE).

## 数据预处理

预处理脚本位于 `preprocess/`，分三部分：`common/`（路径、清单、读图、视野掩码、血管图、几何参数与输出规范）、`traditional/`（传统特征管线的确定性预处理）、`dl/`（深度学习管线的离线缓存与训练集统计）。设计说明见 `数据预处理方案.md`。

运行环境：需要 numpy、Pillow、OpenCV 的 Python（关键点 M2 另需 scipy、scikit-image）；本机使用 `../.venv/Scripts/python.exe`（系统默认 `python` 未安装 cv2）。以下命令在 `大作业/` 目录下执行：

```
../.venv/Scripts/python.exe preprocess/common/manifest.py          # 生成 manifest.csv 与 splits.json
../.venv/Scripts/python.exe preprocess/common/audit.py             # 核对清单与数据一致性，写 audit.json
../.venv/Scripts/python.exe preprocess/traditional/01_prepare_keypoint.py   # 关键点类：绿通道 + CLAHE，长边默认 1024
../.venv/Scripts/python.exe preprocess/traditional/02_prepare_global.py --mode green_clahe   # 全局类：green_raw / green_clahe / green_zscore，默认 384
../.venv/Scripts/python.exe preprocess/dl/01_build_cache.py --image-size 512   # 离线缓存，--image-size 必填
../.venv/Scripts/python.exe preprocess/dl/02_compute_stats.py --image-size 512 # 仅训练集统计，写 stats.json
```

- 常用参数：`--dataset FIRE|Vistel`、`--source-split reference|test`、`--limit N`（只跑前 N 张），其余见各脚本 `--help`。
- 产物全部写入 `dataset/processed/`（被 git 忽略）；同名输出目录参数不一致会报错，不覆盖。
- `stats.json` 默认是 FIRE + Vistel 混合训练集统计；只训练单数据集时加 `--dataset`，会写入 `stats_<dataset>.json`。
- 尚未实现：在线数据增强 `preprocess/dl/03_augment.py`，以及 `02_prepare_global.py` 的 LAB/HSV 模式；标注解析、坐标换算由算法组负责，闭集身份识别评测框架见 `evaluation/README.md`。

## 闭集身份识别评测

`evaluation/` 用于评测“在参考图库中识别测试图身份”的闭集检索/匹配：
图库取全部 `reference`（train + val），查询取 `test`，按 `group_id` 判定是否匹配。
目前提供随机 mock 方法和标准相似度文件接入；三种识别算法实现后只需输出
相似度文件或实现接口，评测器不需要改。

```bash
../.venv/Scripts/python.exe -m evaluation --method mock --dataset all
../.venv/Scripts/python.exe -m evaluation --method file --similarities-dir similarities --method-name method_a
```

指标、文件格式与接口说明见 [evaluation/README.md](evaluation/README.md)。`evaluation` 支持可选的 `--identity manifest|eye` 与 `--gallery full|dedup` 口径，默认 `manifest` / `full` 保持原始 group_id 口径；FIRE 存在同一张图片出现在多个 pair ID 下的情况，详见 `evaluation/README.md` 与 `methods/keypoint/README.md`。

## 关键点匹配方法

`methods/keypoint/` 实现传统关键点方案：M1（SIFT 关键点）与 M2（血管骨架关键点）。输入使用 `preprocess/traditional/01_prepare_keypoint.py` 的预处理产物（不再直接读原始彩照、不重复做 FOV/CLAHE），按统一评测框架输出标准相似度 NPZ 文件；结构与参数见 [methods/keypoint/README.md](methods/keypoint/README.md)。

```bash
../.venv/Scripts/python.exe -m methods.keypoint extract --method m1 --dataset all
../.venv/Scripts/python.exe -m methods.keypoint score --method m1 --dataset all --similarities-dir similarities --identity eye --gallery dedup
../.venv/Scripts/python.exe -m evaluation --method file --similarities-dir similarities --method-name keypoint_m1 --identity eye --gallery dedup
```

FIRE 的 134 个 pair 共 268 行图片，按文件字节去重后只有 124 张唯一图片，按眼等价组合并后为 42 只眼；49/134 张测试图在参考图库中存在字节完全相同的副本，`--gallery dedup` 会移除 50 张参考图（134→84）。对 FIRE 建议在 `score` 与 `evaluation` 同时加 `--identity eye --gallery dedup`。

## 数据集目录结构

数据集只存在于本地，`dataset/` 被 `.gitignore` 整体忽略，不进版本库；输入目录保持原样只读，预处理产物只写 `dataset/processed/`（可删可重建）。完整约定见 `数据预处理方案.md` 第 2 节，路径自检可用 `python preprocess/common/paths.py`。

```
dataset/                                   # DATASET_ROOT，本地目录，不进 git
├─ origin_dataset/                         # 原始解压数据（只读）
│  ├─ FIRE/
│  │  ├─ Images/                           # 268 张 2912×2912 RGB
│  │  ├─ Ground Truth/control_points_<pair>_1_2.txt   # 134 个，原图 2912 坐标
│  │  ├─ Masks/mask.png                    # 2912×2912 共享视野掩码；feature_mask.png 默认不用
│  │  └─ README.txt
│  ├─ vistel_staff_fundus/
│  │  ├─ ImageData_mask/                   # 198 张彩照
│  │  ├─ ImageData_mask_vesselseg/         # 198 张 0–255 灰度血管图
│  │  ├─ odfovea.json                      # 198 个文件名 → 视盘框/黄斑归一化坐标
│  │  ├─ rename_mapping.txt
│  │  └─ EW_multidis_json_results/
│  ├─ FIRE.zip
│  └─ vistel_staff_fundus.zip
├─ FIRE/                                   # 冻结划分输入（只读）
│  ├─ reference/                           # A01_1.jpg … 134 张（每对第 1 张）
│  └─ test/                                # A01_2.jpg … 134 张（每对第 2 张）
├─ Vistel/                                 # 冻结划分输入（只读）
│  ├─ reference/ (158 jpg)  ├─ reference_vessel/ (158 png，同名配对)
│  ├─ test/ (40 jpg)        └─ test_vessel/ (40 png，同名配对)
└─ processed/                              # 全部生成物，可删重建，git 自动忽略
   ├─ manifests/
   │  ├─ manifest.csv                      # 每图一行；路径相对 DATASET_ROOT 且用 / 分隔
   │  ├─ splits.json                       # train/val/test 的 image_id、group_id 与 seed
   │  └─ audit.json                        # 数量/对齐/异常尺寸报告
   ├─ dl/
   │  └─ cache/
   │     └─ size<训练尺寸>/                # 如 size512、size768，各自独立不覆盖
   │        ├─ FIRE/<image_id>.npz
   │        ├─ Vistel/<image_id>.npz
   │        ├─ params.json                 # 缓存参数：尺寸、边距、CLAHE、插值、几何参数
   │        └─ stats.json                  # 只用 train 统计的均值/方差（在线阶段写回）
   └─ traditional/
      ├─ keypoint/
      │  └─ <variant>/                     # 参数名，如 green_clahe_clip2_grid8_long1280
      │     ├─ params.json
      │     └─ <dataset>/<split>/          # 如 FIRE/reference
      │        ├─ images/<image_id>.png    # 预处理图
      │        ├─ masks/<image_id>.png     # fov_mask
      │        └─ meta/<image_id>.json     # 原图尺寸、bbox、scale、crop（几何参数）
      └─ global/
         └─ <variant>/ …
```

- 最低必需输入：六个划分目录（`FIRE/{reference,test}`、`Vistel/{reference,test,reference_vessel,test_vessel}`）、`origin_dataset/FIRE/Ground Truth/`、`origin_dataset/FIRE/Masks/mask.png`、`origin_dataset/vistel_staff_fundus/odfovea.json`；`origin_dataset/FIRE/Images`、`ImageData_mask`、`ImageData_mask_vesselseg` 等原始图不强制存在。
- `manifest.csv` 中的路径都是相对 `DATASET_ROOT` 的 POSIX 路径，不写绝对路径；根目录默认取 `大作业/dataset`，可用环境变量 `FUNDUS_DATASET_ROOT` 或 `--dataset-root` 覆盖。
- train/val 不落盘成目录，只存在于 `splits.json` 与 `manifest.csv` 的 `split` 列；`test` 冻结，不参与任何训练、增强或统计量计算。
- 仓库路径含中文，后续读写图统一用 `np.fromfile`/`cv2.imdecode`、`cv2.imencode`/`tofile`（或 Pillow），不要直接对中文路径调用 `cv2.imread`/`cv2.imwrite`。

## 眼底视网膜身份认证实验代码（`fundus_auth/` + `scripts/`）

与小组成员 `preprocess/` 并行的独立实现：在 FIRE / Vistel 上完成关键点（RootSIFT、SIFT-L2、ORB、深度学习 XFeat）与全局特征（HOG、HSV 颜色直方图、LBP、Gabor）两种槽位的身份认证对比，包含统一冻结划分、验证集阈值调优、错判分析、鲁棒性实验与防过拟合核查。数据根目录默认 `F:/计算机视觉实验作业/dataset`（可用 `FUNDUS_DATA_ROOT` 覆盖），输出统一写入 `outputs/`。

```
fundus_auth/          # config / io_utils / dataset / splits / preprocess
                      # features_keypoint / features_deep(XFeat) / features_global / evaluate
                      # preprocess_team(读取 preprocess/ 产物) / features_dl_team(团队预处理上的深度关键点)
models/xfeat.onnx     # XFeat(CVPR 2024) ONNX 权重 2.79 MB，来源与 SHA-256 见 models/README.md
scripts/
  01_build_index_and_splits.py   索引 + 冻结划分（seed 2026）
  02_run_keypoint.py             RootSIFT / SIFT-L2 / ORB / xfeat 评分矩阵
  03_run_global.py               HOG / HSV / LBP / Gabor 评分矩阵
  04_evaluate.py [--fusion]      统一评测、Youden 阈值调优、融合
  05_robustness.py               RootSIFT + HOG 的 augment.py 增强鲁棒性
  06_error_analysis.py           四类决策结果、FIRE 重复图诊断、错例拼图
  07_figures.py                  报告图表
  08_case_study.py               错判案例匹配可视化
  09_xfeat_ablation.py           XFeat 匹配策略 / 关键点预算 / 提取耗时消融
  10_xfeat_robustness.py         XFeat 增强鲁棒性（Vistel test）
  11_build_full_scores.py        全对分数矩阵（val/test 块复用 + 补算交叉块）
  12_overfit_guard.py            防过拟合核查 A-G（泄漏、阈值、重划分 CV、bootstrap、McNemar 等）
  13_dl_keypoint_preprocess.py   深度关键点接入团队 preprocess/ 产物：XFeat/RootSIFT 跨预处理对比
  14_unified_eval.py             导出标准相似度文件并调用 evaluation/ 统一评测（--build-full 补全团队输入全对矩阵）
  15_unified_eval_audit.py       统一评测标签审计（FIRE pair 标签 vs 按眼诊断）与 ZNORM 分数标定调优
```

```bash
python scripts/02_run_keypoint.py --dataset fire vistel --method xfeat --partitions val test
python scripts/04_evaluate.py --fusion
python scripts/09_xfeat_ablation.py
python scripts/10_xfeat_robustness.py
python scripts/11_build_full_scores.py
python scripts/12_overfit_guard.py
python scripts/13_dl_keypoint_preprocess.py --prepare --jobs 4   # 先跑队友预处理，再对比
python scripts/14_unified_eval.py --build-full --methods xfeat_team sift_team --jobs 12
python scripts/14_unified_eval.py --export --evaluate --collect
python scripts/15_unified_eval_audit.py --audit --tune
```

XFeat 由 OpenCV 5.1 的 `cv2.XFeat_createFromMemory` 在 CPU 上推理（无需 PyTorch / GPU）：输入 640×640、上限 3000 关键点、`scoreThreshold=0`，描述子 L2 归一化后用余弦互近邻（MNN）匹配，再以与 SIFT 相同的 RANSAC 相似变换内点数作为分数。

### 深度关键点接入团队统一预处理（`scripts/13_dl_keypoint_preprocess.py`）

`preprocess_team.py` 只读不写地接入 `preprocess/` 的产物，使深度关键点与其它算法使用同一套 FOV 掩码、视野外接框裁剪、缩放与 CLAHE：

| 输入变体 | 来源 | 内容 |
| --- | --- | --- |
| `team_kp1024` | `preprocess/traditional/01_prepare_keypoint.py` | 绿通道 + CLAHE，长边 1024，FOV 外置 0 |
| `team_dl640_green` | `preprocess/dl/01_build_cache.py --image-size 640` | DL 缓存 `green_clahe`，640×640，FOV 掩码 |
| `team_dl640_rgb` | 同上 | DL 缓存 `image`（RGB→BGR），640×640，FOV 掩码 |

640 是 XFeat 原生输入尺寸；`--prepare` 会按顺序调用队友的 `manifest.py`、`audit.py`、`01_prepare_keypoint.py`、`01_build_cache.py --image-size 640`、`02_compute_stats.py --image-size 640`。XFeat 在三个变体上各跑一遍，RootSIFT 在 `team_kp1024` 与 `team_dl640_green` 上各跑一遍作为同输入对照，评测协议（冻结划分、验证集 Youden 阈值、测试集冻结评估）与第 04 步完全一致，结果写入 `outputs/results/dl_preprocess_ablation.csv` 与 `dl_preprocess_comparison_test.csv`。

### 团队统一评测框架（`evaluation/`）下的复核与调优（`scripts/14`、`scripts/15`）

仓库同步到 `71b21d2` 后新增了队友的统一评测包 `evaluation/`（`python -m evaluation`）：图库为 `manifest.csv` 全部 `reference` 行（train + val），查询为全部 `test` 行，身份标签用 `group_id`，报告 group-level / image-level Top-k、mAP 以及成对验证 AUC、EER、TAR@FAR。`scripts/14_unified_eval.py` 把我们的分数矩阵转成标准相似度文件（`outputs/unified_eval/similarities/<method>/{FIRE,Vistel}.npz`）并原样调用该评测器；`scripts/15_unified_eval_audit.py` 负责标签口径审计与分数标定调优。

**团队输入 + XFeat 的统一评测结果（`xfeat_team`，`team_kp1024` 预处理）**：

| 数据集 | group Top-1 | Top-5 | mAP | AUC | EER | TAR@FAR 1% | TAR@FAR 5% |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FIRE（官方 pair 标签） | 0.2612 | 0.6940 | 0.4495 | 0.9384 | 0.0848 | 0.0299 | 0.2985 |
| Vistel | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 |

FIRE 上所有关键点方法的官方 Top-1 都只有 26%–31%（全局特征 8%–12%），原因不在检索失败：FIRE 的 `group_id` 是图像对名（A01…A134），但 134 张查询中有 49 张与参考图库中**另一对**的参考图逐字节相同（MD5 相同），同眼不同对的参考图也会排在自身对参考图前面；内容算法必然把相同图像排第一，因此这些查询在 pair 标签下不可能 Top-1 正确。用同一评测器的指标函数按眼身份重算（仅诊断）：XFeat（团队输入）Top-1 0.9925、mAP 0.9963、AUC 0.9997、EER 0.0006、TAR@FAR 均为 1.0；全局特征 Top-1 仅 0.62–0.70、AUC 0.79–0.92。Vistel 标签本身是眼，无需诊断，关键点方法全部 1.000。

**选择性调优：逐查询 Z-score 标定（ZNORM）**。统一评测把不同查询的成对分数放在同一阈值下算 AUC / EER / TAR@FAR，而内点数的量纲随图像质量与关键点分布变化。`z = (s - mean_row) / std_row` 在每行内严格单调，不改变 group/image Top-k 与 mAP；对 `xfeat_team` 的结果：FIRE AUC 0.9384→0.9746、EER 0.0848→0.0811、TAR@FAR 1% 0.0299→0.4701、5% 0.2985→0.7612；Vistel AUC 1.0000→0.9996、EER 0→0.0118（几乎无损）。校准后的相似度在 `similarities/xfeat_team_znorm/`，报告在 `reports/xfeat_team_znorm.json`。

产物：`outputs/results/unified_eval_summary.csv`、`unified_eval_audit.csv`、`unified_eval_tuning.csv`，`outputs/unified_eval/similarities/` 与 `reports/`，`outputs/scores/{ds}__team__team_kp1024__{xfeat,sift}__full.npz`。复现需设置 `FUNDUS_DATASET_ROOT` 指向本地 `dataset/`（或给 `evaluation` 传 `--dataset-root`）。
