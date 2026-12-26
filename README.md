# 时空预测基线

## 统一训练与 GPU 调度

`train_all.py` 直接读取本文件各模型章节的训练命令，使用当前 Python 环境启动子进程，无需另装调度依赖。支持空格或逗号分隔多个模型、数据集和 GPU；模型与数据集按笛卡尔积生成任务，按模型优先的顺序入队。

```bash
# 查看模型和支持的数据集
python train_all.py --list

# 单卡依次运行：GWNet/PEMS04 → GWNet/PEMS08 → STID/PEMS04 → STID/PEMS08
python train_all.py --models GWNet STID --datasets PEMS04 PEMS08 --gpus 0

# 两张卡各运行一个实验，空闲卡自动领取队列中的下一个任务
python train_all.py --models GWNet STID STAEformer --datasets PEMS04 PEMS08 KnowAir-YRD --gpus 0 1

# 所有模型、所有 README 已提供命令的数据集
python train_all.py --models all --datasets all --gpus 0,1

# 只预览命令，不训练，不创建日志
python train_all.py --models all --datasets PEMS08 --gpus 0 1 --dry-run
```

`--gpus` 使用物理 GPU 编号，覆盖继承的 `CUDA_VISIBLE_DEVICES`。每个实验独占所选的一张卡；双卡表示同时运行两个独立实验，不是将单个模型拆到两张卡上。调度器不会检测其他程序的 GPU 占用，请选择空闲卡。预览中的分卡仅为示意，实际运行由最先空闲的卡领取任务。

未提供命令的组合默认跳过，添加 `--strict` 可在启动前报错。默认失败后继续运行其余任务；`--fail-fast` 会停止派发新任务，已运行的任务继续完成。Ctrl+C 会停止正在运行的任务及其子进程。调度器以全部成功返回 0、有失败或跳过待运行任务返回 1、中断返回 130。

调度输出保存在 `runs/scheduler/<时间戳-编号>/`：每项任务一个控制台日志，`summary.json` 持续记录命令、GPU、状态和退出码。各模型原有日志和权重目录仍由模型入口维护。需要其他训练环境时使用 `--python /path/to/python`；窗口长度、batch size 等继续按下方命令和各模型配置生效。

## 从仓库根目录运行

以下命令均在包含 `datasets/` 的仓库根目录执行。每个模型按一行命令启动对应数据集训练。统一数据目录中的 `meta.json` 给出了节点数和邻接矩阵情况。对于需要静态邻接矩阵的模型，只列出仓库中存在 `adj_mx.pkl` 的数据集。

实验窗口统一为：交通数据集（METR-LA、PEMS-BAY、PEMS03/04/07/08）使用 **12→12**；KnowAir-BTHSA 和 KnowAir-YRD 使用 **72→72**；其余数据集（包括 BeijingAirQuality）使用 **96→336**。箭头前后分别表示输入长度与预测长度。

| 数据集 | AGCRN | GWNet | HimNet | STAEformer | ST-Norm | STGODE | D2STGNN | DFDGCN | STID |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| BeijingAirQuality | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |
| ETTh1 | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |
| ETTh2 | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |
| Electricity | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |
| ExchangeRate | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |
| KnowAir-BTHSA | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| KnowAir-YRD | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| METR-LA | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS-BAY | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS03 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS04 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS07 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS08 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Weather | ✓ | ✓ | ✓ | ✓ | ✓ | — | — | — | ✓ |

`—` 表示当前未提供对应配置或缺少模型所需的静态邻接矩阵。其他组合都提供对应训练命令。

### 配置位置

各模型使用自身目录中的配置，根目录不再维护重复的 `configs/` 目录。

| 模型 | 实际配置来源 |
|---|---|
| AGCRN | `agcrn/model/*.conf`，窗口默认值见 `utils/sequence_lengths.py`，命令行参数可覆盖 |
| GWNet / ST-Norm | 命令行参数，窗口默认值见 `utils/sequence_lengths.py` |
| HimNet | `HimNet/model/HimNet.yaml` |
| STAEformer | `STAEformer/model/STAEformer.yaml` |
| STGODE | `STGODE/configs/*.yaml` |
| D2STGNN | `d2stgnn/configs/*.yaml` |
| DFDGCN | `dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_*.py` |
| STID | `STID/stid/<数据集>.py` |

### AGCRN
- 目前验证与原实现效果一致

从根目录运行，入口会在 Python 进程内切换到 `agcrn/model/`。`--num_nodes` 与数据列数一致。

```shell
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset BeijingAirQuality --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ETTh1 --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ETTh2 --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset Electricity --num_nodes 321 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ExchangeRate --num_nodes 8 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset KnowAir-BTHSA --num_nodes 228 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 72 --horizon 72
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset KnowAir-YRD --num_nodes 127 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 72 --horizon 72
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset METR-LA --num_nodes 207 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --loss_func mask_mae --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS-BAY --num_nodes 325 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --loss_func mask_mae --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS03 --num_nodes 358 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS04 --num_nodes 307 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS07 --num_nodes 883 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS08 --num_nodes 170 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 12 --horizon 12
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset Weather --num_nodes 21 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32 --seed 2026 --lag 96 --horizon 336
```

### GWNet
- 目前验证与原实现效果一致

无邻接矩阵的数据集使用自适应图。下面命令默认使用 `cuda:0`，CPU 可追加 `--device cpu`。

```shell
python GWNet/train.py --data datasets/BeijingAirQuality --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ETTh1 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ETTh2 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/Electricity --num_nodes 321 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ExchangeRate --num_nodes 8 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/KnowAir-BTHSA --num_nodes 228 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-BTHSA/adj_mx.pkl --adjtype doubletransition --input_length 72 --seq_length 72
python GWNet/train.py --data datasets/KnowAir-YRD --num_nodes 127 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-YRD/adj_mx.pkl --adjtype doubletransition --input_length 72 --seq_length 72
python GWNet/train.py --data datasets/METR-LA --num_nodes 207 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/METR-LA/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS-BAY --num_nodes 325 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS-BAY/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS03 --num_nodes 358 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS03/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS04 --num_nodes 307 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS04/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS07 --num_nodes 883 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS07/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS08 --num_nodes 170 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS08/adj_mx.pkl --adjtype doubletransition --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/Weather --num_nodes 21 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --input_length 96 --seq_length 336
```

### HimNet
- 目前验证与原实现效果一致

入口从 `HimNet/model/HimNet.yaml` 读取配置。

```shell
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d BeijingAirQuality -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d ETTh1 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d ETTh2 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d Electricity -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d ExchangeRate -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d KnowAir-BTHSA -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d KnowAir-YRD -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d METR-LA -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS-BAY -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS03 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS04 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS07 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS08 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d Weather -g 0
```

### STAEformer
- 目前验证与原实现效果一致

入口从 `STAEformer/model/STAEformer.yaml` 读取配置。

```shell
python STAEformer/model/train.py -d BeijingAirQuality -g 0
python STAEformer/model/train.py -d ETTh1 -g 0
python STAEformer/model/train.py -d ETTh2 -g 0
python STAEformer/model/train.py -d Electricity -g 0
python STAEformer/model/train.py -d ExchangeRate -g 0
python STAEformer/model/train.py -d KnowAir-BTHSA -g 0
python STAEformer/model/train.py -d KnowAir-YRD -g 0
python STAEformer/model/train.py -d METR-LA -g 0
python STAEformer/model/train.py -d PEMS-BAY -g 0
python STAEformer/model/train.py -d PEMS03 -g 0
python STAEformer/model/train.py -d PEMS04 -g 0
python STAEformer/model/train.py -d PEMS07 -g 0
python STAEformer/model/train.py -d PEMS08 -g 0
python STAEformer/model/train.py -d Weather -g 0
```

### ST-Norm
- 目前验证与原实现效果一致

```shell
python GWNet/train.py --data datasets/BeijingAirQuality --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ETTh1 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ETTh2 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/Electricity --num_nodes 321 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/ExchangeRate --num_nodes 8 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
python GWNet/train.py --data datasets/KnowAir-BTHSA --num_nodes 228 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-BTHSA/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 72 --seq_length 72
python GWNet/train.py --data datasets/KnowAir-YRD --num_nodes 127 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-YRD/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 72 --seq_length 72
python GWNet/train.py --data datasets/METR-LA --num_nodes 207 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/METR-LA/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS-BAY --num_nodes 325 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS-BAY/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS03 --num_nodes 358 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS03/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS04 --num_nodes 307 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS04/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS07 --num_nodes 883 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS07/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/PEMS08 --num_nodes 170 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS08/adj_mx.pkl --adjtype doubletransition --snorm --tnorm --input_length 12 --seq_length 12
python GWNet/train.py --data datasets/Weather --num_nodes 21 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjtype identity --snorm --tnorm --input_length 96 --seq_length 336
```

### STGODE

STGODE 从 `STGODE/configs/<数据集>.yaml` 读取配置，使用数据集目录中的静态邻接矩阵。

```shell
python STGODE/run_stode.py --dataset KnowAir-BTHSA
python STGODE/run_stode.py --dataset KnowAir-YRD
python STGODE/run_stode.py --dataset METR-LA
python STGODE/run_stode.py --dataset PEMS-BAY
python STGODE/run_stode.py --dataset PEMS03
python STGODE/run_stode.py --dataset PEMS04
python STGODE/run_stode.py --dataset PEMS07
python STGODE/run_stode.py --dataset PEMS08
```

### D2STGNN
- 目前验证与原实现效果一致

```shell
python d2stgnn/main.py --dataset KnowAir-BTHSA
python d2stgnn/main.py --dataset KnowAir-YRD
python d2stgnn/main.py --dataset METR-LA
python d2stgnn/main.py --dataset PEMS-BAY
python d2stgnn/main.py --dataset PEMS03
python d2stgnn/main.py --dataset PEMS04
python d2stgnn/main.py --dataset PEMS07
python d2stgnn/main.py --dataset PEMS08
```

### DFDGCN

每次运行从头训练，不自动续训。独立训练状态保存在 `runs/checkpoints/DFDGCN/<数据集>/training_runs/<唯一编号>/`，旧权重保留。

```shell
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_KnowAir-BTHSA.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_KnowAir-YRD.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_METR-LA.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_PEMS-BAY.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_PEMS03.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_PEMS04.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_PEMS07.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c dfdgcn/DFDGCN/examples/DFDGCN/DFDGCN_PEMS08.py --gpus 0
```

### STID

每次启动 STID 训练都从头开始，不自动加载旧训练状态。各次训练状态分别保存在 `runs/checkpoints/STID/<数据集>/training_runs/<唯一编号>/`，旧文件保留；独立评估仍可通过 `--checkpoint` 加载指定权重。

STID 使用共享加载器时，y 始终保留原始尺度；训练、验证、测试统一只对模型预测值反标准化，再计算损失和指标。保存的预测值、标签和历史数值均为原始尺度；此路径不使用配置中的 `RESCALE` 开关决定评估尺度。已有权重无需重训：先进入 `STID/` 目录，再运行 `python experiments/evaluate.py --config stid/<数据集>.py --checkpoint <权重绝对路径> --gpus 0` 重新评估。配置路径使用相对于 `STID/` 的路径，checkpoint 可以使用绝对路径。

入口从 `STID/stid/` 读取对应数据集的 Python 配置，使用仓库根目录的 `datasets/` 数据。以下命令在仓库根目录执行，`--gpus 0` 指定 GPU 0。输入长度、预测长度和 batch size 在对应配置文件中设置。

```shell
python STID/experiments/train.py --cfg STID/stid/BeijingAirQuality.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/KnowAir-BTHSA.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/KnowAir-YRD.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/ETTh1.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/ETTh2.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/Electricity.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/ExchangeRate.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/METR-LA.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/PEMS-BAY.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/PEMS03.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/PEMS04.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/PEMS07.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/PEMS08.py --gpus 0
python STID/experiments/train.py --cfg STID/stid/Weather.py --gpus 0
```

STID 的输入/预测长度遵循上方统一协议，batch size 等训练参数在对应配置文件中设置。三个空气质量数据集按小时采样，每天 24 个时间槽；数据划分沿用各自 `meta.json`。
