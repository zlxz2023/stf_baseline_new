# 统一数据加载

从仓库根目录执行 `python run_baseline.py --config configs/experiment.yaml`。也可以用原训练脚本加同样的 `--config` 参数，此时可省略 model。Graph-WaveNet-master/test.py 强制使用测试模式。旧版各项目的配置结构需要转换。

```yaml
model: AGCRN
data:
  dataset_dir: datasets/PEMS08
  train_val_test_ratio: [0.6, 0.2, 0.2]
  input_len: 12
  output_len: 12
  batch_size: 32
  shuffle: true
  num_workers: 0
model_args:
  rnn_units: 64
mode: train
device: cpu
seed: 42
epochs: 100
lr: 0.001
weight_decay: 0.0
patience: 15
clip_grad: null
```

data 直接传给 data.get_dataloader。只需指定前五项。dataset_dir 和可选 checkpoint 路径相对仓库根目录，图文件相对 dataset_dir。默认权重路径为 checkpoints/<模型>/<数据集>_<输入步数>_<预测步数>.pt。不同实验如需保留多个权重请分别指定 checkpoint。mode 设为 test 可直接评估。

共用 Adam、标准化数值通道的 L1 损失、原尺度验证 MAE 早停和 utils.metric 的 MAE、RMSE、WMAPE（忽略原尺度为零的目标）。原训练入口的独立调度器、课程学习等策略不会启用。model_args 只放模型超参数，节点数、输入输出维度和窗口长度由数据决定。

| model | 输入与配置 |
| --- | --- |
| AGCRN | 数值。支持 rnn_units、num_layers、embed_dim、cheb_k、default_graph |
| D2STGNN | 数值和日历。使用双向转移图。支持 num_hidden、node_hidden、time_emb_dim、dropout、k_t、k_s、gap、steps_per_day。input_len > 5 × (k_t - 1)，output_len 须为 gap 的倍数，默认 gap 为 3 |
| Graph-WaveNet | 数值和日内时间。graph.adjtype 默认为 doubletransition。无静态图时显式设置 graph.use_static 为 false，保留自适应图 |
| HimNet | 历史三通道和未来日历。训练时支持教师强制 |
| ST-Norm | 数值。默认开启 snorm_bool 与 tnorm_bool |
| STAEformer | 历史三通道，可配置嵌入维度和注意力层数 |
| STGODE | 历史三通道。需要 torchdiffeq 和空间图。可指定 graph.semantic 为仅用训练数据生成的 N×N 语义邻接矩阵 .npy，需自行核对节点顺序、数据划分和图的来源。省略时需要 fastdtw，使用训练段计算，可配置 steps_per_day、sigma1 和 thres1 |

空间图统一通过 data.load_adj 加载，graph.adj 默认 adj_mx.pkl。节点顺序应与 data.csv 一致。HimNet、STAEformer、D2STGNN、STGODE 的 model_args.steps_per_day 默认 288，小时数据可设为 24。
