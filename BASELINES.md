# Baseline 数据加载与运行

从仓库根目录运行 `python run_baseline.py --config configs/experiment.yaml`。也可在各模型的原入口传入 `--config`，此时可省略 model。根入口按模型选择原脚本，训练、验证、测试和指标均由各项目执行。

单独运行和批量调度都可以通过 `--seed` 指定随机种子，默认值为 2026，允许指定 0。批量调度中的每个任务使用相同的种子。模型日志会记录实际使用的种子。

```bash
python run_baseline.py --config configs/AGCRN/KnowAir-BTHSA.yaml --device cuda:0 --seed 42
python run_batch.py --gpus 0 1 --datasets PEMS08 METR-LA KnowAir-BTHSA --seed 42
```

```yaml
model: AGCRN
data:
  dataset_dir: datasets/PEMS08
  train_val_test_ratio: [0.7, 0.1, 0.2]
  input_len: 12
  output_len: 12
  batch_size: 64
  shuffle: true
  num_workers: 0
mode: train
model_args:
  rnn_units: 64
```

data 传入 data.get_dataloader。dataset_dir 和显式 checkpoint 相对仓库根目录，graph.adj 相对数据集目录。节点数和窗口长度从加载结果获取。各模型沿用自身随机种子和批次顺序。使用相同 data 可保证划分、标准化和滑窗一致。

模型结构参数放在 model_args。训练选项默认在顶层，D2STGNN 使用 optim_args。可用 epochs 覆盖轮数。

| model | 训练配置 |
| --- | --- |
| AGCRN | loss_func、real_value、lr_init、lr_decay、lr_decay_step（整数列表）、early_stop_patience、grad_norm。沿用 PEMS08 或 PEMS04 的默认值。debug 默认 true，设为 false 可在 log_dir 下保存 best_model.pth |
| D2STGNN | 从原 configs 下的同名 YAML 读取默认值，用 optim_args 覆盖 lrate、lr_sche_steps、warm_epochs、if_cl、cl_epochs、patience 等。无对应文件时需提供完整 model_args 和 optim_args。保留原脚本的轮次上界，训练从 1 到 epochs - 1。恢复训练用 mode 为 resume 并指定 start_up.resume_epoch |
| Graph-WaveNet | learning_rate、weight_decay、save。原布尔开关默认关闭，完整图模型需在 model_args 中启用 gcn_bool 和 addaptadj。randomadj 控制自适应图初始化，aptonly 控制仅使用自适应图。graph.use_static 为 false 时跳过静态图文件 |
| HimNet | 读取原 HimNet.yaml 对应数据集配置。支持 loss、lr、milestones、clip_grad、early_stop，教师强制由 model_args.use_teacher_forcing 控制 |
| STAEformer | 读取原 STAEformer.yaml 对应数据集配置。支持 lr、milestones、lr_decay_rate、clip_grad、early_stop。新数据集需指定 loss（huber 或 masked_mae）、lr 和 milestones |
| ST-Norm | lr、version。model_args 可设置 channels、layers、snorm_bool、tnorm_bool。每 10 轮按验证集各预测步 RMSE 之和选模 |
| STGODE | lr。保留 AdamW、SmoothL1Loss、StepLR 和验证集 RMSE 选模 |

测试时设置 mode 为 test 并提供对应模型的 checkpoint。Graph-WaveNet 可使用 test.py。训练保存规则沿用各项目，AGCRN 测试需指向实际生成的 best_model.pth。

空间图使用 data.load_adj，graph.adj 默认 adj_mx.pkl。D2STGNN 要求 output_len 是 gap 的倍数，input_len 大于 5 × (k_t - 1)。

STGODE 依赖 torchdiffeq 和 fastdtw。空间图在归一化前检查对称性，仅对非对称矩阵取逐元素最大值 max(A, A.T)。语义图每次只用训练集第一个通道，按 steps_per_day 计算完整天的平均日曲线，再用 FastDTW（radius=6）、距离标准化、高斯核（sigma1）和阈值（thres1）构图。无需 distance.csv 或 temadj.npy。

设备由启动参数 `--device cpu` 或 `--device cuda:0` 指定，默认优先使用 CUDA，不可用时使用 CPU。
