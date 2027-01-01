# 闭集身份识别评测框架

目标：给定一批参考图和一批测试图，对每张测试图在参考图库中找同一
`group_id` 的参考图。这是一个**闭集图像检索/身份识别**任务，不是疾病分类，
也不是“识别患者个人身份”。

## 数据协议

- **参考图库**：`manifest.csv` 中 `source_split == "reference"` 的全部图片，包含 train 和 val。
- **测试图**：`source_split == "test"` 的图片。
- **身份标签**：`group_id`。FIRE 中同一图像对共享 `group_id`；Vistel 中同一只眼共享 `group_id`。
- **闭集约束**：每张测试图的 `group_id` 必须能在参考图库中找到；否则评测报错。
- **数据集**：FIRE 与 Vistel 分开评测，默认两个都测。

### 身份口径与图库口径

默认 `--identity manifest --gallery full` 直接使用 manifest 的 `group_id` 与全部参考图。
另外提供两个可选口径，用于处理 FIRE 同一张图片出现在多个 pair 下的情况：

- `--identity eye`：把字节完全相同的图片所连接的 `group_id` 合并成同一只眼，
  合并后标签取组内字典序最小的原 `group_id`；
- `--gallery dedup`：从图库中移除与任意测试图字节相同的参考图，避免靠完全相同
  的副本直接拿到满分；若移除后某测试图身份没有参考图，会按闭集校验报错。

FIRE 实测：134 个 pair 共 268 行图片，按文件字节去重后只有 124 张唯一图片，
按字节去重合并后为 42 只眼；49/134 张测试图在参考图库中存在字节完全相同的
参考图（属于其他 pair ID），`--gallery dedup` 会移除 50 张参考图（134→84）。
不处理时，严格 `manifest` 口径下这些测试图即使方法正确也会被判错，因此 FIRE
建议使用 `--identity eye --gallery dedup`，并可同时报告 `--identity eye --gallery full`
对照。Vistel 没有重复图片，两种口径结果一致。

## 指标

检索指标：

- **Top-1 / Top-k**：正确身份是否排在第一名 / 前 k 名；
- **mAP**：平均精度；
- **group_level**：先按 `group_id` 把同一身份的参考图分数聚合（默认 `max`，也可 `mean`），再排名；
- **image_level**：直接对参考图排名；Vistel 同一眼有多张参考图时会与 group_level 不同。

> group_level 的每个测试图只有一个正确身份，所以其 `mAP` 等价于平均倒数排名（MRR）。
> 如果希望按同一身份的多张参考图计算传统多正例 mAP，请使用 image_level 的 `mAP`。

成对验证指标（所有测试图 × 参考图的组合，同一 `group_id` 为正样本）：

- **AUC**：ROC 曲线下面积；
- **EER**：等错误率；
- **TAR@FAR**：给定 FAR 目标下的最大真阳性率；
- **pairs**：正/负样本对数。

在闭集身份识别里，通常最后看的是 **group_level Top-1（身份识别准确率）**；
其余指标用于辅助分析。

> 并列分数按参考图/身份的排序顺序稳定打破；验证指标使用全部测试图-参考图
> 成对分数，因此会受到参考图库组成影响，不同图库的结果不可直接横比。

## 运行

在仓库根目录执行（需要先有 `manifest.csv`；没有真实数据集时可用测试里的合成数据）：

```bash
# 先用随机 mock 验证框架
python -m evaluation --method mock --dataset all

# 三种算法把相似度文件写到 similarities/ 后评测
python -m evaluation --method file --similarities-dir similarities --method-name method_a
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--dataset-root` | 数据集根目录；默认由 `DatasetLayout` 解析 |
| `--dataset all\|FIRE\|Vistel` | 评测哪些数据集，默认 `all` |
| `--identity manifest\|eye` | 身份口径：原 group_id 或按字节相同图片合并的眼等价组，默认 `manifest` |
| `--gallery full\|dedup` | 图库口径：全部参考图或去掉与测试图字节相同的参考图，默认 `full` |
| `--method mock\|file` | 内置方法；三种实际算法通过 `file` 接入 |
| `--similarities-dir` | `--method file` 的相似度文件目录 |
| `--method-name` | 写入报告的方法名；file 模式默认取目录名 |
| `--top-k 1,5,10` | Top-k 的 k 列表 |
| `--aggregate max\|mean` | 同身份多张参考图的聚合方式 |
| `--far-targets 0.01,0.05` | TAR@FAR 的 FAR 目标 |
| `--output` | 报告 JSON 路径；默认写入 `dataset/processed/evaluation/<method>.json` |

## 接入三种算法

### 方式一：输出标准相似度文件（推荐）

每种方法建一个目录，放两个文件：

```text
similarities/
├─ FIRE.npz
└─ Vistel.npz
```

每个 `.npz` 包含：

| 键 | 含义 |
|---|---|
| `query_ids` | 测试图 `image_id` 数组 |
| `reference_ids` | 参考图 `image_id` 数组 |
| `scores` | 形状 `(len(query_ids), len(reference_ids))`，越大越相似 |

参考规模：FIRE 的矩阵约为 `134×134`；Vistel 约为 `40×158`（测试图 × 参考图）。

生成示例：

```python
import numpy as np
from preprocess.common.paths import DatasetLayout
from evaluation import load_evaluation_split, write_similarity_npz

layout = DatasetLayout.from_env()
split = load_evaluation_split(layout, "FIRE")

# scores: (测试图数, 参考图数)，由你们的方法算出
scores = my_method(split.queries, split.references)
write_similarity_npz(
    "similarities/FIRE.npz",
    [sample.image_id for sample in split.queries],
    [sample.image_id for sample in split.references],
    scores,
)
```

然后：

```bash
python -m evaluation --method file --similarities-dir similarities --method-name method_a
```

评测器会校验 ID 集合，并按自己的查询/参考顺序重排行列；IDs 顺序不必和
manifest 完全一致，但集合必须一致。

### 方式二：实现 Python 接口

如果你们希望直接在同一进程里调用方法：

```python
class MyMatcher:
    name = "my_method"

    def __init__(self, ...):
        ...

    def similarity(self, queries, references):
        # 返回 shape = (len(queries), len(references)) 的 numpy 数组
        ...
```

用 Python 调用：

```python
from evaluation import evaluate_all, write_report
from preprocess.common.paths import DatasetLayout

layout = DatasetLayout.from_env()
report = evaluate_all(layout, MyMatcher(...))
write_report(report, "report.json")
```

方法接收的是 `Sample`：包含 `dataset`、`image_id`、`source_split`、`split`、
原始图/血管图/掩码/标注路径、`data_root` 等，**不包含 `group_id`**，避免把
评测标签直接泄露给方法。需要读取哪一路预处理结果由方法适配器自行决定；
三种方法可以像预处理分支那样分别使用关键点、全局特征或 DL 缓存。

## 报告

JSON 报告主要结构：

```json
{
  "method": "method_a",
  "task": "closed_set_identification",
  "datasets": {
    "FIRE": {
      "counts": {"queries": 134, "references": 134},
      "metrics": {
        "group_level": {"top1": 0.0, "top_k": {"1": 0.0, "5": 0.0, "10": 0.0}, "mAP": 0.0},
        "image_level": {"top1": 0.0, "top_k": {}, "mAP": 0.0},
        "verification": {"auc": 0.0, "eer": 0.0, "tar_at_far": {}, "pairs": {}}
      },
      "per_query": [
        {"image_id": "A01_2", "group_id": "A01", "group_rank": 1, "predicted_group": "A01"}
      ]
    },
    "Vistel": {}
  }
}
```

## 限制

- 只支持闭集；没有开放集拒识/未知身份阈值。
- 图库固定为全部 reference（train + val），不是课程示例里的 6:2:2 划分。
- `audit.py` 仍负责检查真实数据结构；评测框架不解析控制点/血管标注，
  也不做标注坐标换算。
- 当前框架只提供 mock 和文件读取方法，不包含三种识别算法本身。

测试入口：`pytest tests/test_evaluation_*.py -q`。
