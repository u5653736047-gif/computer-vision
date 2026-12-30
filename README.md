# computer-vision

Licensed under the [MIT License](LICENSE).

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
   │        ├─ params.json                 # 缓存参数：尺寸、边距、CLAHE、插值、坐标映射
   │        └─ stats.json                  # 只用 train 统计的均值/方差（在线阶段写回）
   └─ traditional/
      ├─ keypoint/
      │  └─ <variant>/                     # 参数名，如 green_clahe_clip2_grid8_long1280
      │     ├─ params.json
      │     └─ <dataset>/<split>/          # 如 FIRE/reference
      │        ├─ images/<image_id>.png    # 预处理图
      │        ├─ masks/<image_id>.png     # fov_mask
      │        └─ meta/<image_id>.json     # 原图尺寸、bbox、scale、crop（坐标映射）
      └─ global/
         └─ <variant>/ …
```

- 最低必需输入：六个划分目录（`FIRE/{reference,test}`、`Vistel/{reference,test,reference_vessel,test_vessel}`）、`origin_dataset/FIRE/Ground Truth/`、`origin_dataset/FIRE/Masks/mask.png`、`origin_dataset/vistel_staff_fundus/odfovea.json`；`origin_dataset/FIRE/Images`、`ImageData_mask`、`ImageData_mask_vesselseg` 等原始图不强制存在。
- `manifest.csv` 中的路径都是相对 `DATASET_ROOT` 的 POSIX 路径，不写绝对路径；根目录默认取 `大作业/dataset`，可用环境变量 `FUNDUS_DATASET_ROOT` 或 `--dataset-root` 覆盖。
- train/val 不落盘成目录，只存在于 `splits.json` 与 `manifest.csv` 的 `split` 列；`test` 冻结，不参与任何训练、增强或统计量计算。
- 仓库路径含中文，后续读写图统一用 `np.fromfile`/`cv2.imdecode`、`cv2.imencode`/`tofile`（或 Pillow），不要直接对中文路径调用 `cv2.imread`/`cv2.imwrite`。
