# 预处理与评测框架测试

这些测试针对 `preprocess/` 下的预处理代码和 `evaluation/` 下的身份识别评测框架，不训练模型。

## 运行

在仓库根目录执行：

```bash
python -m pytest tests -q
```

依赖：`pytest`、`numpy`、`Pillow`、`opencv-python`、`scipy`、`scikit-image`。测试所需的图片由 `tests/_support.py` 现场生成，不需要真实 FIRE/Vistel 数据集，也不联网。需要 OpenCV 的用例在缺少 OpenCV 时会自动跳过。

## 测试文件

| 文件 | 覆盖内容 |
|---|---|
| `test_paths.py` | 数据集目录结构、路径解析、缺失项检查、CLI |
| `test_io_fundus.py` | 图像读写、格式转换、中文路径、错误输入 |
| `test_meta.py` | `params.json`、JSON/PNG/NPY 写入、几何参数 meta |
| `test_fov.py` | FOV 掩码、裁剪框、缩放、FIRE/Vistel 视野分支 |
| `test_vessel.py` | 血管图读取、二值化、同步缩放 |
| `test_manifest.py` | 清单生成、按组划分、test 冻结规则、命名错误 |
| `test_audit.py` | 数据审计的通过/失败分支与 CLI |
| `test_traditional_keypoint.py` | 关键点预处理脚本 |
| `test_traditional_global.py` | 全局预处理三种模式与 z-score |
| `test_dl_cache.py` | 深度学习离线缓存 |
| `test_dl_stats.py` | 仅训练集的归一化统计量 |
| `test_e2e.py` | 全链路、重复运行一致性、跨工作目录运行 |
| `test_evaluation_metrics.py` | group 聚合、Top-1/Top-k、mAP、AUC、EER、TAR@FAR |
| `test_evaluation_data.py` | 参考图库/测试查询构造、闭集校验 |
| `test_evaluation_methods.py` | 标准相似度文件读写、mock/file 方法适配器 |
| `test_evaluation_runner.py` | 评测报告结构与指标计算 |
| `test_evaluation_cli.py` | 评测命令行 |
| `test_evaluation_protocols.py` | eye 身份合并、dedup 图库与 CLI 协议记录 |
| `test_methods_keypoint.py` | 关键点方法：RootSIFT、匹配打分、血管骨架、预处理数据读取、评测接入与 CLI |

## 说明

- 小数据集的图像为 64×64。`audit.py` 里写死了真实数据的数量和标准尺寸，测试通过 `monkeypatch` 临时替换成小数据集规模。
- 以数字开头的脚本（如 `01_prepare_keypoint.py`）由 `conftest.py` 按文件路径加载。
- `test_audit.py::test_invalid_manifest_values_are_detected` 当前标记为 `xfail`：`run_audit` 在记录 `manifest_values` 失败后仍用非法 dataset 查 `STANDARD_SIZES`，会抛 `KeyError`，导致审计报告无法完成。
- 评测框架测试使用合成 manifest、mock 相似度和标准相似度文件，不需要真实数据集，也不需要三种识别算法已经完成。
