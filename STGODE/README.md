# STGODE
This is an implementation of [Spatial-Temporal Graph ODE Networks for Traffic Flow Forecasting](https://arxiv.org/abs/2106.12931) 

## Run

From the repository root:

```bash
python STGODE/run_stode.py --dataset PEMS08
```

The default is PEMS04. The original `--filename pems08` spelling also works.
Install PyTorch, torchdiffeq, numpy, scipy, pandas, PyYAML, tqdm and fastdtw.

STGODE uses `utils/logger.py` for console and file logging by default.
The legacy `--log` flag is still accepted. Outputs follow the AGCRN layout
under the repository root.

- Logs use `runs/log/STGODE/<dataset>/info_MMDD-HHMM.log`.
- Best weights use `runs/checkpoints/STGODE/<dataset>/STGODE-<dataset>-YYYY-MM-DD-HH-MM-SS.pt`.

Testing reloads the weights with the lowest validation RMSE from the current run.

## Dataset

Each `STGODE/configs/<dataset>.yaml` specifies the dataset directory, split,
window sizes, batch size, graph and sampling frequency. The supplied configs
use a 70/10/20 split and batches of 32. Traffic datasets use 12-step history
and forecasts; KnowAir datasets use 72-step history and 72-step forecasts. Use `--train-ratio 0.6 --valid-ratio 0.2
--batch-size 16` for the previous split and batch size.

The shared `data.get_dataloader` reads `datasets/<dataset>/data.csv`.
Inputs contain the standardized value, time of day and day of week.
Training uses standardized targets and evaluation uses original units.
Testing uses `utils/metric.py` to report MAE, RMSE and WMAPE for each horizon
and across all horizons, ignoring zero targets. WMAPE is reported as a ratio.
The spatial graph uses symmetrized weights from `adj_mx.pkl` via `data.load_adj`.
FastDTW uses all complete days from the full dataset, matching the reference
semantic-graph construction. The first run caches distances in
`stgode_dtw_<steps_per_day>_<profile_hash>.npy` in the dataset directory.

## Reference
Please cite our paper if you use the model in your own work:
```
@inproceedings{fang2021spatial,
  title={Spatial-Temporal Graph ODE Networks for Traffic Flow Forecasting},
  author={Fang, Zheng and Long, Qingqing and Song, Guojie and Xie, Kunqing},
  booktitle={Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery \& Data Mining},
  pages={364--373},
  year={2021}
}
```



