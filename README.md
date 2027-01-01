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
