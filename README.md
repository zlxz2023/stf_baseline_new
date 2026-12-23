# 已完成的更改
- AGCRN
- GWNet
- HimNet
- STAEformer
- ST-Norm
- STGODE
- D2STGNN
- DFDGCN

## 从仓库根目录运行各模型

在包含 `datasets/`、`configs/` 和本文件的目录打开终端，激活已安装模型依赖的 Python 环境。点击表头跳到对应模型，复制目标数据集的**一行命令**即可启动训练。各模型沿用各自的训练配置，数据划分比例可能不同。

表中 **✓** 表示下方有训练命令，**预备** 表示需要先生成 GWNet 入口读取的单位矩阵，**缺配置** 表示当前训练入口没有该数据集的配置，**缺图及配置** 表示同时缺少配置和 `adj_mx.pkl`。

| 数据集 | [AGCRN](#agcrn) | [GWNet](#gwnet) | [HimNet](#himnet) | [STAEformer](#staeformer) | [ST-Norm](#st-norm) | [STGODE](#stgode) | [D2STGNN](#d2stgnn) | [DFDGCN](#dfdgcn) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| BeijingAirQuality | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |
| Electricity | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |
| ETTh1 | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |
| ETTh2 | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |
| ExchangeRate | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |
| KnowAir-BTHSA | ✓ | ✓ | 缺配置 | 缺配置 | ✓ | ✓ | 缺配置 | 缺配置 |
| KnowAir-YRD | ✓ | ✓ | 缺配置 | 缺配置 | ✓ | ✓ | 缺配置 | 缺配置 |
| METR-LA | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS-BAY | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS03 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 缺配置 | ✓ |
| PEMS04 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| PEMS07 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | 缺配置 | ✓ |
| PEMS08 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Weather | ✓ | 预备 | 缺配置 | 缺配置 | ✓ | 缺图及配置 | 缺图及配置 | 缺图及配置 |

### AGCRN

入口会从进程工作目录读取 `PEMSD4_AGCRN.conf`。命令只在 Python 进程内切换目录，按 CSV 列数传入 `--num_nodes`，并用 `--debug False` 开启最佳权重保存。

```shell
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset BeijingAirQuality --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset Electricity --num_nodes 321 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ETTh1 --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ETTh2 --num_nodes 7 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset ExchangeRate --num_nodes 8 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset KnowAir-BTHSA --num_nodes 228 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset KnowAir-YRD --num_nodes 127 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset METR-LA --num_nodes 207 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS-BAY --num_nodes 325 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS03 --num_nodes 358 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS04 --num_nodes 307 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS07 --num_nodes 883 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset PEMS08 --num_nodes 170 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
python -c "import os, runpy; os.chdir('agcrn/model'); runpy.run_path('Run.py', run_name='__main__')" --mode train --debug False --dataset Weather --num_nodes 21 --val_ratio 0.1 --test_ratio 0.2 --batch_size 32
```

### GWNet

有图数据集使用自己的 `adj_mx.pkl` 和自适应图。其余 6 个数据集使用 `--aptonly --randomadj`，模型只学习自适应图。当前入口在处理 `--aptonly` 前会先读取邻接文件，因此**仅运行无图数据集时**，先在根目录执行一次下面的命令，按节点数在 `runs/GWNet/identity/` 下生成单位矩阵供入口读取。

```shell
python -c "from pathlib import Path; import pickle, numpy as np; p=Path('runs/GWNet/identity'); p.mkdir(parents=True, exist_ok=True); [(p/f'{n}.pkl').write_bytes(pickle.dumps(([], {}, np.eye(n, dtype=np.float32)))) for n in (7, 8, 21, 321) if not (p/f'{n}.pkl').exists()]"
```

下面的命令默认使用 `cuda:0`，使用 CPU 时在行末追加 `--device cpu`。

```shell
python GWNet/train.py --data datasets/BeijingAirQuality --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/7.pkl --adjtype identity
python GWNet/train.py --data datasets/Electricity --num_nodes 321 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/321.pkl --adjtype identity
python GWNet/train.py --data datasets/ETTh1 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/7.pkl --adjtype identity
python GWNet/train.py --data datasets/ETTh2 --num_nodes 7 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/7.pkl --adjtype identity
python GWNet/train.py --data datasets/ExchangeRate --num_nodes 8 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/8.pkl --adjtype identity
python GWNet/train.py --data datasets/KnowAir-BTHSA --num_nodes 228 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-BTHSA/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/KnowAir-YRD --num_nodes 127 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/KnowAir-YRD/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/METR-LA --num_nodes 207 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/METR-LA/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/PEMS-BAY --num_nodes 325 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS-BAY/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/PEMS03 --num_nodes 358 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS03/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/PEMS04 --num_nodes 307 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS04/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/PEMS07 --num_nodes 883 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS07/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/PEMS08 --num_nodes 170 --batch_size 32 --gcn_bool --addaptadj --randomadj --adjdata datasets/PEMS08/adj_mx.pkl --adjtype doubletransition
python GWNet/train.py --data datasets/Weather --num_nodes 21 --batch_size 32 --gcn_bool --addaptadj --randomadj --aptonly --adjdata runs/GWNet/identity/21.pkl --adjtype identity
```

### HimNet

HimNet 需要安装 `matplotlib` 和 `torchinfo`。入口从 `HimNet/scripts/` 相对定位 `../model/HimNet.yaml`。命令在 Python 进程内处理工作目录。配置名 `METRLA` 和 `PEMSBAY` 分别对应目录 `METR-LA` 和 `PEMS-BAY`。

```shell
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d METRLA -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMSBAY -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS03 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS04 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS07 -g 0
python -c "import os, runpy; os.chdir('HimNet/scripts'); runpy.run_path('train.py', run_name='__main__')" -d PEMS08 -g 0
```

### STAEformer

入口使用 `STAEformer/model/STAEformer.yaml`，会自动去掉数据集参数中的连字符。

```shell
python STAEformer/model/train.py -d METR-LA -g 0
python STAEformer/model/train.py -d PEMS-BAY -g 0
python STAEformer/model/train.py -d PEMS03 -g 0
python STAEformer/model/train.py -d PEMS04 -g 0
python STAEformer/model/train.py -d PEMS07 -g 0
python STAEformer/model/train.py -d PEMS08 -g 0
```

### ST-Norm

显式指定 12 步输入、12 步预测和批大小 32。

```shell
python ST-Norm/main.py --mode train --dataset BeijingAirQuality --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset Electricity --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset ETTh1 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset ETTh2 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset ExchangeRate --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset KnowAir-BTHSA --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset KnowAir-YRD --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset METR-LA --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset PEMS-BAY --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset PEMS03 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset PEMS04 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset PEMS07 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset PEMS08 --n_his 12 --n_pred 12 --batch_size 32
python ST-Norm/main.py --mode train --dataset Weather --n_his 12 --n_pred 12 --batch_size 32
```

### STGODE

入口读取 `configs/STGODE/<数据集>.yaml` 和数据集目录中的 `adj_mx.pkl`。首次构建语义图需要安装 `fastdtw`，模型依赖 `torchdiffeq`。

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

入口只读取 `d2stgnn/configs/<数据集>.yaml`。从头训练时，将对应文件的 `start_up.mode` 设为 `scratch`，设备由 `start_up.device` 指定。

```shell
python d2stgnn/main.py --dataset METR-LA
python d2stgnn/main.py --dataset PEMS-BAY
python d2stgnn/main.py --dataset PEMS04
python d2stgnn/main.py --dataset PEMS08
```

### DFDGCN

需要安装 `easy-torch`、`easydict` 和 `setproctitle`。入口会把 `dfdgcn/DFDGCN/` 加入模块搜索路径，`-c` 使用从 `examples/` 开始的配置名。

```shell
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_METR-LA.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS-BAY.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS03.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS04.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS07.py --gpus 0
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS08.py --gpus 0
```
