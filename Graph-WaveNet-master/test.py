import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "Graph-WaveNet-master"))
from run_baseline import options, load_data

import time
import torch
import numpy as np
import pandas as pd
import util
from engine import trainer
from model import gwnet, F
from baseline_models import spatial_graph
from baseline_reporting import logger, report_test


def main():
    cfg = options("Graph-WaveNet")
    params = dict(gcn_bool=False, addaptadj=False, aptonly=False, randomadj=False,
                  in_dim=2, nhid=32, dropout=0.3, epochs=100, weight_decay=0.0001,
                  learning_rate=cfg.get("lr", 0.001), print_every=50, expid=1,
                  plotheatmap=False)
    params.update(cfg)
    params.update(cfg["model_args"])
    dataloader = load_data(cfg["data"])
    ds = dataloader["train_loader"].dataset
    params.update(num_nodes=ds.data.shape[1], seq_length=ds.output_len)
    args = SimpleNamespace(**params)
    device = torch.device(args.device)
    scaler = dataloader["scaler"]
    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint:
        Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    supports = adjinit = None
    if args.gcn_bool and args.graph.get("use_static", True):
        adj_mx = spatial_graph(ds, args.graph, args.graph.get("adjtype", "doubletransition"))
        supports = [torch.tensor(i).to(device) for i in adj_mx]
        if not args.randomadj:
            adjinit = supports[0]
        if args.aptonly:
            supports = None

    model =  gwnet(device, args.num_nodes, args.dropout, supports=supports, gcn_bool=args.gcn_bool, addaptadj=args.addaptadj, aptinit=adjinit, in_dim=args.in_dim, out_dim=args.seq_length, residual_channels=args.nhid, dilation_channels=args.nhid, skip_channels=args.nhid*8, end_channels=args.nhid*16)
    model.to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()


    logger.info('model load successfully')


    scaler = dataloader['scaler']
    outputs = []
    targets = []
    for iter, (x, y) in enumerate(dataloader['test_loader']):
        testx = x[..., :args.in_dim].to(device)
        testx = testx.transpose(1,3)
        with torch.no_grad():
            preds = model(testx)[..., -1:].transpose(1,3)
        outputs.append(preds.squeeze(1))
        targets.append(y[..., 0].transpose(1, 2))

    yhat = torch.cat(outputs,dim=0)
    realy = scaler.inverse_transform(torch.cat(targets).to(device))


    report_test(scaler.inverse_transform(yhat).transpose(1, 2), realy.transpose(1, 2))

    if args.plotheatmap:
        import matplotlib.pyplot as plt
        import seaborn as sns
        adp = F.softmax(F.relu(torch.mm(model.nodevec1, model.nodevec2)), dim=1)
        device = torch.device('cpu')
        adp.to(device)
        adp = adp.cpu().detach().numpy()
        adp = adp*(1/np.max(adp))
        df = pd.DataFrame(adp)
        sns.heatmap(df, cmap="RdYlBu")
        plt.savefig("./emb"+ '.pdf')

    if args.num_nodes < 100 or args.seq_length < 12:
        return
    y12 = realy[:,99,11].cpu().detach().numpy()
    yhat12 = scaler.inverse_transform(yhat[:,99,11]).cpu().detach().numpy()

    y3 = realy[:,99,2].cpu().detach().numpy()
    yhat3 = scaler.inverse_transform(yhat[:,99,2]).cpu().detach().numpy()

    df2 = pd.DataFrame({'real12':y12,'pred12':yhat12, 'real3': y3, 'pred3':yhat3})
    df2.to_csv('./wave.csv',index=False)


if __name__ == "__main__":
    main()
