# DFDGCN
Dynamic Frequency Domain Graph Convolutional Network for Traffic  Forecasting

## Training with the shared data loader

Run from the repository root with PyTorch, pandas >= 2, NumPy, SciPy, easy-torch, easydict and setproctitle installed.

~~~sh
python dfdgcn/DFDGCN/examples/run.py -c examples/DFDGCN/DFDGCN_PEMS08.py --gpus 0
~~~

Choose PEMS03, PEMS04, PEMS07, PEMS08, METR-LA or PEMS-BAY in the config filename.
For CPU training set CFG.GPU_NUM to 0 in that config.
The runner reads datasets/{dataset}/data.csv and adj_mx.pkl through the top-level data package.
It uses 60/20/20 splits for traffic flow and 70/10/20 for speed.
The loader standardizes the history channel using training statistics.
The runner restores predictions to the original units before computing loss and metrics.
Test results use `utils.metric.metric` for each forecast step and the full test set.
MAE, RMSE and WMAPE exclude zero targets. WMAPE is reported as a ratio.

Each run uses the repository's shared logger and AGCRN naming convention.

- Logs go to `runs/log/DFDGCN/{dataset}/info_MMDD-HHmm.log`.
- The lowest validation MAE updates `runs/checkpoints/DFDGCN/{dataset}/DFDGCN-{dataset}-YYYY-MM-DD-HH-mm-ss.pt`.

The best checkpoint uses the EasyTorch format with weights under `model_state_dict`.
Each invocation starts training from scratch without restoring previous weights, optimizer state or epoch counters.
Training state is saved in a fresh `runs/checkpoints/DFDGCN/{dataset}/training_runs/{unique_id}/` directory.
Existing checkpoints are retained; the best-model path above is unchanged.

[![preprint](https://img.shields.io/static/v1?label=arXiv&message=2402.03885&color=B31B1B&logo=arXiv)](https://arxiv.org/abs/2312.11933 "DFDGCN")


**This paper has been accepted by ICASSP2024.**

We appreciate you reviewing our work and you can use it if you want to cite it:

```bibtex
@inproceedings{li2024dynamic,
  title={Dynamic Frequency Domain Graph Convolutional Network for Traffic Forecasting},  
  author={Li, Yujie and Shao, Zezhi and Xu, Yongjun and Qiu, Qiang and Cao, Zhaogang and Wang, Fei},
  booktitle={ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages={5245--5249},
  year={2024},
  organization={IEEE}
}
```

**Acknowledgement:**

Our work is developed based on BasicTS, if you are interested in more work on time series forecasting, you can refer to this Standard and Fair Time Series Forecasting Benchmark and Toolkit: https://github.com/GestaltCogTeam/BasicTS

[![Github](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/GestaltCogTeam/BasicTS)

If you have questions please email liyujie23s@ict.ac.cn or liyujie231@mails.ucas.ac.cn

### Long input adaptation

The model uses `seq_len` (set from `CFG.DATASET_INPUT_LEN`) to size a learned
temporal aggregation convolution after the forecast head. All historical
positions in `skip` are retained. The convolution width is
`max(seq_len, receptive_field) - receptive_field + 1`.

The original padding is unchanged: only histories shorter than the receptive
field are left-padded inside the model; no extra position is added by the
runner. With the default architecture, 12-step inputs add no aggregation
parameters, while 96-step inputs use a kernel width of 84. Long-input
checkpoints must be retrained to include the new aggregation parameters.
