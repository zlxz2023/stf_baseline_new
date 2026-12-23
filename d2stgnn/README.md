# Decoupled Dynamic Spatial-Temporal Graph Neural Network for Traffic Forecasting

Code for our VLDB'22 paper: "[Decoupled Dynamic Spatial-Temporal Graph Neural Network for Traffic Forecasting](https://arxiv.org/abs/2206.09112)".

<img src="figures/D2STGNN.png" alt="D2STGNN" style="zoom:42%;" />

> We all depend on mobility, and vehicular transportation affects the daily lives of most of us. Thus, the ability to forecast the state of traffic in a road network is an important functionality and a challenging task. Traffic data is often obtained from sensors deployed in a road network. Recent proposals on spatial-temporal graph neural networks have achieved great progress at modeling complex spatial-temporal correlations in traffic data, by modeling traffic data as a diffusion process. However, intuitively, traffic data encompasses two different kinds of hidden time series signals, namely the diffusion signals and inherent signals. Unfortunately, nearly all previous works coarsely consider traffic signals entirely as the outcome of the diffusion, while neglecting the inherent signals, which impacts model performance negatively. To improve modeling performance, we propose a novel Decoupled Spatial-Temporal Framework (DSTF) that separates the diffusion and inherent traffic information in a data-driven manner, which encompasses a unique estimation gate and a residual decomposition mechanism. The separated signals can be handled subsequently by the diffusion and inherent modules separately. Further, we propose an instantiation of DSTF, Decoupled Dynamic Spatial-Temporal Graph Neural Network (D2STGNN), that captures spatial-temporal correlations and also features a dynamic graph learning module that targets the learning of the dynamic characteristics of traffic networks. Extensive experiments with four real-world traffic datasets demonstrate that the framework is capable of advancing the state-of-the-art.

## 1. Table of Contents

```text
configs         ->  model and data settings for each dataset
../data         ->  shared time series and graph loaders
../datasets     ->  dataset folders at the repository root
models          ->  model implementation and training pipeline
../runs         ->  logs and checkpoints
```

## 2. Requirements

Install PyTorch, NumPy, pandas 2.0+, SciPy, PyYAML, scikit-learn and torchinfo.

## 3. Data Preparation

The shared loader reads `datasets/<dataset>/data.csv` and `adj_mx.pkl` from the
repository root. The timestamp is the first CSV column. Order the remaining
columns to match the graph nodes. The supplied configs cover METR-LA, PEMS-BAY,
PEMS04 and PEMS08. Set `data_args.train_val_test_ratio` in the dataset YAML
to change the chronological split.

## 4. Training the D2STGNN Model

From the repository root, run

```bash
python d2stgnn/main.py --dataset PEMS08
```

## 5. Loading a Trained D2STGNN Model

Set `start_up.mode` to `test` in `d2stgnn/configs/<dataset>.yaml` and run the
same command. Test mode loads the most recent run's best weights. Pass
`--checkpoint <path>` in test or resume mode to select specific weights.
The default paths under the repository root are

- `runs/log/D2STGNN/<dataset>/info_MMDD-HHMM.log`
- `runs/checkpoints/D2STGNN/<dataset>/D2STGNN-<dataset>-YYYY-MM-DD-HH-MM-SS.pt`
- `runs/checkpoints/D2STGNN/<dataset>/D2STGNN-<dataset>_resume.pt`

Use weights trained with the shared loader.
It standardizes inputs using training observations and keeps targets in original
units. The previous PEMS04 and PEMS08 pipeline used min-max scaling.

## 6 Results and Visualization

<img src="figures/TheTable.png" alt="TheTable" style="zoom:80%;" />

<img src="figures/Visualization.png" alt="Visualization" style="zoom:100%;" />

## 7. More Related Works

- [STEP: Pre-training-Enhanced Spatial-Temporal Graph Neural Network For Multivariate Time Series Forecasting. SIGKDD 2022.](https://github.com/zezhishao/STEP)

- [BasicTS: An Open Source Standard Time Series Forecasting Benchmark.](https://github.com/zezhishao/BasicTS)

## 8. Citing

If you find this repository useful for your work, please consider citing it as follows:

```bibtex
@article{DBLP:journals/pvldb/ShaoZWWXCJ22,
  author    = {Zezhi Shao and
               Zhao Zhang and
               Wei Wei and
               Fei Wang and
               Yongjun Xu and
               Xin Cao and
               Christian S. Jensen},
  title     = {Decoupled Dynamic Spatial-Temporal Graph Neural Network for Traffic
               Forecasting},
  journal   = {Proc. {VLDB} Endow.},
  volume    = {15},
  number    = {11},
  pages     = {2733--2746},
  year      = {2022}
}
```

## References

[1] Atwood J, Towsley D. Diffusion-convolutional neural networks[J]. Advances in neural information processing systems, 2016, 29: 1993-2001.

[2] Guo S, Lin Y, Feng N, et al. Attention based spatial-temporal graph convolutional networks for traffic flow forecasting[C]//Proceedings of the AAAI Conference on Artificial Intelligence. 2019, 33(01): 922-929.

[3] Guo S, Lin Y, Wan H, et al. Learning dynamics and heterogeneity of spatial-temporal graph data for traffic forecasting[J]. IEEE Transactions on Knowledge and Data Engineering, 2021.
