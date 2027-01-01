# 关键点匹配方法（M1 / M2）

本包实现传统关键点方案的两种方法，输入改用 `preprocess/traditional/01_prepare_keypoint.py`
产出的确定性预处理结果，打分结果通过 `evaluation/` 的统一闭集身份识别评测器评测。

## 方法

- **M1（SIFT 关键点）**：在预处理后的 CLAHE 绿通道图上检测 SIFT 关键点
  （最多 1200 个，contrastThreshold 0.02），描述子转 RootSIFT。
- **M2（血管骨架关键点）**：先得到与预处理几何对齐的血管二值图：
  Vistel 用官方分割图按 meta 的 `crop_box` 与输出尺寸裁剪缩放；
  FIRE 无标注，在降采样增强图上做 Frangi 血管ness，取视野内响应最高的 10%。
  对血管骨架取分叉/交叉点（可选端点），用梯度方向直方图确定主方向后计算 SIFT
  描述子，同样转 RootSIFT。
- **匹配打分**：RootSIFT 内积（余弦相似度）做 Top-2 + Lowe ratio test +
  互为最近邻检查，再用 RANSAC 拟合相似变换统计内点数。主分数
  `score_norm = 内点数 / min(两张图关键点数)`，同时保留 `score_raw`（内点数）。

## 输入与缓存

- 输入目录：`dataset/processed/traditional/keypoint/<variant>/<dataset>/<source_split>/`
  的 `images/`、`masks/`、`meta/`，默认 variant 为
  `green_clahe_long1024_clip2_grid8_m16_area`。若不存在，先运行：
  ```bash
  python preprocess/traditional/01_prepare_keypoint.py
  ```
- 描述子缓存：`dataset/processed/keypoint/descriptors/<dataset>_<method>/<variant>/<image_id>.npz`，
  目录下的 `params.json` 记录提取参数，参数不一致会报错不覆盖。
- 详细分数矩阵：`dataset/processed/keypoint/scores/<variant>/<dataset>_<method>.npz`，
  含 `query_ids`、`reference_ids`、`score_raw`、`score_norm`、`n_matches`、`n_inliers`。
- 依赖：`numpy`、`opencv-python`、`scipy`、`scikit-image`（M2 的 Frangi 与骨架化）。

## 运行

```bash
# 预计算描述子（可重复运行，已有缓存自动跳过）
python -m methods.keypoint extract --method m1 --dataset all

# 计算相似度并写出 evaluation 标准文件 similarities/<dataset>.npz
python -m methods.keypoint score --method m1 --dataset all --similarities-dir similarities --identity eye --gallery dedup

# 用统一评测器评测
python -m evaluation --method file --similarities-dir similarities --method-name keypoint_m1 --identity eye --gallery dedup
```

`score` 的默认口径仍是 `--identity manifest --gallery full`（与 evaluation 默认一致），
此时若包含 FIRE 会打印警告；`score` 与 `evaluation` 必须传相同的 `--identity` / `--gallery`。

### FIRE 重复图与推荐口径

FIRE 的 134 个 pair 共 268 行图片，按文件字节去重后只有 124 张唯一图片，同一张图
会出现在多个 pair ID 下（按字节相同图片合并后只有 42 只眼），且 49/134 张测试图
在图库中存在字节完全相同的参考图副本（属于不同 pair ID）；`--gallery dedup` 会移除
50 张参考图（134→84）。因此对 FIRE 建议使用：

```bash
python -m methods.keypoint score --method m1 --dataset FIRE \
  --similarities-dir similarities --identity eye --gallery dedup
python -m evaluation --method file --similarities-dir similarities \
  --method-name keypoint_m1 --dataset FIRE --identity eye --gallery dedup
```

- `--identity eye`：把共享字节相同图片的 group_id 合并为同一只眼；
- `--gallery dedup`：图库移除与任意测试图字节相同的参考图，避免靠完全相同的
  副本拿到满分。

Vistel 没有重复图片，两种口径结果一致。

## 常用参数（`extract` 与 `score` 通用）

| 参数 | 默认 | 说明 |
|---|---|---|
| `--method m1\|m2` | `m1` | 关键点提取方法 |
| `--variant` | `green_clahe_long1024_clip2_grid8_m16_area` | 关键点预处理 variant |
| `--nfeatures` | 1200 | M1 SIFT 最多关键点数 |
| `--contrast` | 0.02 | M1 SIFT contrastThreshold |
| `--desc-size` | 28 | M2 固定关键点描述子 patch 尺寸 |
| `--include-endpoints` | 关 | M2 同时使用骨架端点 |
| `--fire-percentile` | 90 | M2 FIRE 血管ness 阈值百分位 |
| `--fire-scale` | 512 | M2 FIRE 血管分割工作边长 |

`score` 额外参数：`--dataset`、`--similarities-dir`、`--method-name`、
`--identity`、`--gallery`、`--ratio`、`--min-sim`、`--no-mutual`、
`--max-matches`、`--min-matches`、`--reproj`。
