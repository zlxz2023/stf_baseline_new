# ST-Norm
This is a implementation of ST-Norm. The implementations of backbone [Wavenet](https://github.com/nnzhan/Graph-WaveNet) is cited from the published resource.

# Requirements
Python 3.8+, NumPy, pandas 2.0+, SciPy and PyTorch

 
## Model Training
```
python ST-Norm/main.py --mode train --dataset Electricity --snorm 1 --tnorm 1
python ST-Norm/main.py --mode train --dataset PEMS08 --n_his 12 --n_pred 12 --batch_size 32
```
### Arguments
Run these commands from the repository root. The shared loader in `data/` reads
`datasets/<dataset>/data.csv` and infers the node count from its value columns.
The default dataset is Electricity, with 16 input steps, 3 output steps and
8 samples per batch. Use `--train_val_test_ratio 0.7 0.1 0.2` to set the
chronological split (default shown). The model uses only the value channel.
Training uses standardized targets. Evaluation reports metrics in original units.

model: WaveNet backbone.
snorm: whether use spatial normalization.  
tnorm: whether use temporal normalization.  
dataset: dataset name.  
version: version number.  
hidden_channels: number of hidden channels.  
n_pred: number of output steps.  
n_his: number of input steps.  
n_layers: number of hidden layers.

## Model Evaluation
```
python ST-Norm/main.py --mode eval --dataset Electricity --version 0
python ST-Norm/main.py --mode eval --dataset PEMS08 --n_his 12 --n_pred 12 --version 0
```

Logs go to the console and `runs/log/ST-Norm/<dataset>/info_MMDD-HHMM.log`.
Each training run saves its best weights to
`runs/checkpoints/ST-Norm/<dataset>/ST-Norm-<dataset>-YYYY-MM-DD-HH-MM-SS.pt`.
Keep the adjacent `.txt` index with the weights. It identifies the latest run
for each model configuration and version (default 0). Evaluation also supports
older `.h5` files in `ST-Norm/MODEL/<dataset>/`. Use the same window lengths
and split ratios for training and evaluation.

## Citation
```
@inproceedings{deng2021st,
  title={ST-Norm: Spatial and Temporal Normalization for Multi-variate Time Series Forecasting},
  author={Deng, Jinliang and Chen, Xiusi and Jiang, Renhe and Song, Xuan and Tsang, Ivor W},
  booktitle={Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery \& Data Mining},
  pages={269--278},
  year={2021}
}
```
```
@ARTICLE{9935292,
  author={Deng, Jinliang and Chen, Xiusi and Jiang, Renhe and Song, Xuan and Tsang, Ivor W.},
  journal={IEEE Transactions on Knowledge and Data Engineering}, 
  title={A Multi-View Multi-Task Learning Framework for Multi-Variate Time Series Forecasting}, 
  year={2023},
  volume={35},
  number={8},
  pages={7665-7680},
  keywords={Task analysis;Time series analysis;Forecasting;Correlation;Multitasking;Transformers;Predictive models;Time series forecasting;deep learning;normalization;multi-view multi-task learning},
  doi={10.1109/TKDE.2022.3218803}}

```
