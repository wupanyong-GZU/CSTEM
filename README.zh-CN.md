# CSTEM 交通状态预测

[English](README.md) · [MIT 许可证](LICENSE)

CSTEM 使用历史流量或速度序列预测多个节点的未来状态。时域分支通过多尺度时间卷积和自适应节点聚合提取上下文，结合节点身份和日历特征，为每个片段选取 4 个条件专家中的 2 个，并同时使用共享专家。频域分支对历史序列进行三路复数滤波和低秩校正。两个分支分别预测，最后通过可学习的标量门控相加。

本仓库只包含 CSTEM 完整模型、训练与评估代码和测试。数据集和训练权重需自行准备。

## 快速验证

在仓库根目录运行。建议使用 Python 3.12，最低版本为 3.10。使用 GPU 时请先安装与本机 CUDA 环境匹配的 PyTorch。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

测试会自动生成一段小型序列，在 CPU 上训练一轮，保存并重新加载权重，检查评估结果是否一致。无需下载真实数据。

## 准备数据

输入按时间升序排列，保持采样间隔和节点顺序一致，提前处理缺失值。支持以下格式。

- **NPZ 文件**。键 `data` 对应形状为 `[时间步数, 节点数]` 的信号数组，可附加形状为 `[时间步数, 2]` 的 `marks` 数组。例如 `np.savez("traffic.npz", data=values, marks=marks)`。
- **二进制文件**。同一目录放置按行存储的 float32 或 float64 格式 `data.dat` 与 `desc.json`。例如 PEMS08 的描述文件可写为 `{"shape":[17856,170,3],"time_interval_minutes":5}`。

两种格式也支持单通道或三通道数组 `[T,N,F]`。三通道依次为预测信号、日内时段编号除以每日时段数、星期编号除以 7。所有节点共享同一组时间标记。原始交通数据如包含流量、占有率和速度，请先单独选出目标变量，避免把另外两列当作日历特征。

没有时间标记时，程序假定第一条记录从午夜开始，按固定间隔生成相对日历。可通过 `--start-weekday` 指定起始星期，周一为 0，周日为 6。其他起始时间请显式提供时间标记。采样间隔优先使用数据描述文件中的分钟数，缺省为 5 分钟。

| 数据集 | 时间步数 | 节点数 | 采样间隔 | 变量 |
| --- | ---: | ---: | ---: | --- |
| PEMS04 | 16992 | 307 | 5 分钟 | 流量 |
| PEMS08 | 17856 | 170 | 5 分钟 | 流量 |
| METR-LA | 34272 | 207 | 5 分钟 | 速度 |
| ChengDuCity | 17280 | 524 | 10 分钟 | 速度 |

## 训练与评估

每次训练指定一个新的输出目录。以下命令依次演示 PEMS08 训练、重新评估和成都 192 步训练。

```bash
python train.py --data data/PEMS08/data.dat --horizon 96 --output outputs/pems08-h96
python train.py --data data/PEMS08/data.dat --evaluate outputs/pems08-h96
python train.py --data data/ChengDu_City/data.dat --interval 10 --horizon 192 --lr 0.003 --seed 12 --output outputs/chengdu-h192
python train.py --help
```

默认优先使用 CUDA，也可通过 `--device cpu` 指定 CPU。显存不足时可降低训练批大小 `--batch-size`。测试时请保持数据、时间标记和节点顺序与训练时一致。

- 默认历史长度为 96，预测长度通过 `--horizon` 分别设置为 96、192、336、720。默认片段长度 16，步长 8，右侧填充 8，专家层和混合层各 2 层。
- 默认优化器为 AdamW，权重衰减为 0，初始学习率 0.0001，每 25 轮减半。最多训练 100 轮，验证集 MAE 连续 15 轮不改善时停止。默认随机种子为 2023。不同归档实验可能使用不同学习率和种子，成都示例采用该次归档的 0.003 和 12。
- 数据按时间先后以 6∶2∶2 划分，分别在各段内以步长 1 滑窗。仅用训练集信号计算全局均值和标准差。训练损失为原始量纲的 MAE，模型反向传播时已加入路由辅助项，无需重复相加。
- 在每个测试批次内逐预测步计算 MAE、RMSE、MAPE，按批次元素数量加权，再对各步取均值。MAPE 仅对正目标值计算，分母为目标值加 0.001，空掩码记为零。结果为比例，乘 100 后才是百分数。批次边界会影响 RMSE 和 MAPE，比较实验时建议固定评估批大小为 64。

训练会生成最佳权重 `best.pt`、配置及标准化参数 `config.json`、验证结果 `validation.json`、测试均值 `metrics.json` 和逐步指标 `per_step.csv`。重新评估仅读取已有结果目录并打印指标。

## 单独使用模型

```python
import torch
from cstem import CSTEMConfig, CSTEMModel
from cstem.data import calendar

cfg = CSTEMConfig(enc_in=8, seq_len=96, pred_len=192, time_interval_minutes=5)
model = CSTEMModel(cfg).eval()
history = torch.randn(2, 96, 8)
marks = torch.from_numpy(calendar(96, 5))[None].expand(2, -1, -1)
with torch.no_grad():
    forecast = model(history, marks)
assert forecast.shape == (2, 192, 8)
```

该示例只验证输入输出形状。真实推理时，先加载训练权重，用训练集统计量标准化输入，再对模型输出执行 `forecast * std + mean`。模型默认从节点嵌入学习邻接关系，不需要图文件。

模型配置和融合逻辑在 [model.py](cstem/model.py)，片段表示、专家路由和频域预测分别在 [patches.py](cstem/patches.py)、[experts.py](cstem/experts.py)、[spectral.py](cstem/spectral.py)。数据处理与指标计算见 [data.py](cstem/data.py) 和 [metrics.py](cstem/metrics.py)。

## 许可证

CSTEM 采用 [MIT 许可证](LICENSE)。原实验框架声明见 [第三方声明](THIRD_PARTY_NOTICES.md)。
