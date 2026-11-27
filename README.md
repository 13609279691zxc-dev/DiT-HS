# DiT-HS 王朗训练与测试

DiT-HS 使用 Sentinel-2 光学时序、Sentinel-1 升轨 SAR 和逐期 hillshade 重建缺测影像。
运行配置使用 `corrected_v2` 地形几何及 10 m 对齐网格。

## 安装

验证环境为 Python 3.10.18、PyTorch 2.5.1 和 CUDA 12.1。训练和重建测试使用 NVIDIA GPU。

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 训练和验证

在代码根目录运行。将环境变量指向王朗数据包解压得到的 `wanglang_clean`。

```powershell
$env:WANGLANG_ROOT = 'D:/datasets/wanglang_clean'
python tools/train_corrected_hillshade.py
python tools/train_corrected_hillshade.py --train
```

第一条 Python 命令检查传感器数组、地形和掩膜，并准备固定验证遮挡。
第二条 Python 命令开始训练。训练读取 Fold 1–3 的 140 块，Fold 4 的 46 块用于
逐序列验证和权重选择。SAR 归一化取训练 fold 的统计。训练权重与运行配置写到
`results/corrected_independent_20261113/` 下面对应的运行目录。

## 王朗测试

在代码根目录运行，将 `RUN_DIR` 替换为本次王朗训练生成的运行目录。
测试读取 `wanglang_clean` 的 Fold 5，共 46 块。使用 Fold 5 的固定合成遮挡，
在原始真值有效的像元上汇总 RMSE、MAE、PSNR、R²、SAM 和逐波段指标。

```powershell
python tools/evaluate_release.py --config RUN_DIR/config.yaml --checkpoint RUN_DIR/checkpoints/Model_best.pth --dataset-root D:/datasets/wanglang_clean --out results/test_wanglang
```

测试结果写入 `results/test_wanglang/metrics.json`。`--max-patches 1` 可试跑一个 patch。
评估的光学数值采用 `clip(DN, 0, 8000) / 8000`。测试使用与训练配置匹配的检查点。

许可证与上游来源见 [LICENSE](LICENSE)。
