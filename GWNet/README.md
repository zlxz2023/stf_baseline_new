# Graph WaveNet for Deep Spatial-Temporal Graph Modeling

This is the original pytorch implementation of Graph WaveNet in the following paper: 
[Graph WaveNet for Deep Spatial-Temporal Graph Modeling, IJCAI 2019] (https://arxiv.org/abs/1906.00121).  A nice improvement over GraphWavenet is presented by Shleifer et al. [paper](https://arxiv.org/abs/1912.07390) [code](https://github.com/sshleifer/Graph-WaveNet).



<p align="center">
  <img width="350" height="400" src=./fig/model.png>
</p>

## Requirements
- python 3
- see `requirements.txt`


## Data Preparation

### Step1: Download METR-LA and PEMS-BAY data from [Google Drive](https://drive.google.com/open?id=10FOTa6HXPqX8Pf5WRoRwcFnW9BrNZEIX) or [Baidu Yun](https://pan.baidu.com/s/14Yy9isAIZYdU__OYEQGa_g) links provided by [DCRNN](https://github.com/liyaguang/DCRNN).

### Step2: Process raw data 

```
# Create data directories
mkdir -p data/{METR-LA,PEMS-BAY}

# METR-LA
python generate_training_data.py --output_dir=data/METR-LA --traffic_df_filename=data/metr-la.h5

# PEMS-BAY
python generate_training_data.py --output_dir=data/PEMS-BAY --traffic_df_filename=data/pems-bay.h5

```
## Train Commands

```
python train.py --gcn_bool --adjtype doubletransition --addaptadj  --randomadj
```



### Long input adaptation

Pass the raw history length through `--input_length`. When more than one
historical position remains after the temporal blocks, a learned temporal
convolution aggregates all remaining positions after the forecast head.
This also applies to the ST-Norm variant.

Training, validation and testing pass raw histories directly to the model.
Only histories shorter than the receptive field are left-padded inside the
model. The aggregation width is `max(input_len, receptive_field) - receptive_field + 1`:
with the default architecture it is 1 for 12-step inputs and 84 for 96-step inputs.
The default 12-step configuration adds no temporal aggregation parameters.
Long-input checkpoints from the earlier external-padding implementation must
be retrained because the aggregation kernel width has changed from 85 to 84.
