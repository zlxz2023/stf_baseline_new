import argparse
import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
from data.dataloader import get_dataloader
from utils.sequence_lengths import get_sequence_lengths
from utils.metric import metric
import util
from model import *
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cuda:3',help='')
parser.add_argument('--data',type=str,default=os.path.join(PROJECT_ROOT, 'datasets', 'METR-LA'),help='dataset directory')
parser.add_argument('--adjdata',type=str,default=None,help='adj data path')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--snorm', action='store_true', help='enable spatial normalization')
parser.add_argument('--tnorm', action='store_true', help='enable temporal normalization')
parser.add_argument('--input_length',type=int,default=None,help='input sequence length, same as GWNet/train.py')
parser.add_argument('--seq_length',type=int,default=None,help='output sequence length')
parser.add_argument('--val_ratio', type=float, default=0.1, help='validation split ratio, same as GWNet/train.py')
parser.add_argument('--test_ratio', type=float, default=0.2, help='test split ratio, same as GWNet/train.py')
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--in_dim',type=int,default=2,help='inputs dimension')
parser.add_argument('--num_nodes',type=int,default=207,help='number of nodes')
parser.add_argument('--batch_size',type=int,default=64,help='batch size')
parser.add_argument('--learning_rate',type=float,default=0.001,help='learning rate')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--weight_decay',type=float,default=0.0001,help='weight decay rate')
parser.add_argument('--checkpoint',type=str,help='')
parser.add_argument('--plotheatmap',type=str,default='True',help='')


args = parser.parse_args()
default_input, default_output = get_sequence_lengths(args.data)
if args.input_length is None:
    args.input_length = default_input
if args.seq_length is None:
    args.seq_length = default_output
if args.adjdata is None:
    args.adjdata = os.path.join(args.data, 'adj_mx.pkl')




def main():
    logger = util.get_gwnet_logger(args.data)
    logger.info("Arguments: %s", args)
    if args.val_ratio < 0 or args.test_ratio <= 0 or args.val_ratio + args.test_ratio >= 1:
        raise ValueError('--val_ratio must be >= 0, --test_ratio must be > 0, and their sum must be < 1')
    device = torch.device(args.device)

    _, _, adj_mx = util.load_adj(args.adjdata,args.adjtype)
    supports = [torch.tensor(i).to(device) for i in adj_mx]
    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None

    dataset = os.path.basename(os.path.normpath(args.data))
    null_val = 0.0 if dataset in ("METR-LA", "PEMS-BAY") else np.nan
    model = gwnet(device, args.num_nodes, args.dropout, supports=supports, gcn_bool=args.gcn_bool, addaptadj=args.addaptadj, aptinit=adjinit, in_dim=args.in_dim, out_dim=args.seq_length, residual_channels=args.nhid, dilation_channels=args.nhid, skip_channels=args.nhid * 8, end_channels=args.nhid * 16, snorm_bool=args.snorm, tnorm_bool=args.tnorm, input_len=args.input_length)
    model.to(device)
    model.load_state_dict(torch.load(args.checkpoint))
    model.eval()


    logger.info('Loaded model from %s', args.checkpoint)

    dataloader = get_dataloader(
        args.data,
        train_val_test_ratio=[1 - args.val_ratio - args.test_ratio, args.val_ratio, args.test_ratio],
        input_len=args.input_length,
        output_len=args.seq_length,
        batch_size=args.batch_size,
    )
    scaler = dataloader['scaler']
    outputs = []
    realy = []

    for iter, (x, y) in enumerate(dataloader['test_loader']):
        testx = x[..., :args.in_dim].to(device)
        testx = testx.transpose(1,3)
        realy.append(y[..., 0].to(device).transpose(1, 2))
        with torch.no_grad():
            preds = model(testx)
        outputs.append(preds.squeeze(-1).transpose(1, 2))

    realy = torch.cat(realy, dim=0)
    yhat = scaler.inverse_transform(torch.cat(outputs, dim=0)[:realy.size(0)])
    for i in range(realy.size(-1)):
        mae, rmse, wmape = metric(yhat[..., i], realy[..., i], null_val)
        logger.info("Horizon %02d, MAE: %.4f, RMSE: %.4f, WMAPE: %.4f", i + 1, mae, rmse, wmape)
    mae, rmse, wmape = metric(yhat, realy, null_val)
    logger.info("All Steps, MAE: %.4f, RMSE: %.4f, WMAPE: %.4f", mae, rmse, wmape)


    if args.plotheatmap == "True":
        adp = F.softmax(F.relu(torch.mm(model.nodevec1, model.nodevec2)), dim=1)
        device = torch.device('cpu')
        adp.to(device)
        adp = adp.cpu().detach().numpy()
        adp = adp*(1/np.max(adp))
        df = pd.DataFrame(adp)
        sns.heatmap(df, cmap="RdYlBu")
        plt.savefig("./emb"+ '.pdf')

    y12 = realy[:,99,11].cpu().detach().numpy()
    yhat12 = yhat[:,99,11].cpu().detach().numpy()

    y3 = realy[:,99,2].cpu().detach().numpy()
    yhat3 = yhat[:,99,2].cpu().detach().numpy()

    df2 = pd.DataFrame({'real12':y12,'pred12':yhat12, 'real3': y3, 'pred3':yhat3})
    df2.to_csv('./wave.csv',index=False)


if __name__ == "__main__":
    main()
