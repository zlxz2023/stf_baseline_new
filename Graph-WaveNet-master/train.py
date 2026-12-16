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

    engine = trainer(scaler, args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                         args.learning_rate, args.weight_decay, device, supports, args.gcn_bool, args.addaptadj,
                         adjinit)


    logger.info("start training...")
    his_loss =[]
    val_time = []
    train_time = []
    for i in range(1,args.epochs+1):
        #if i % 10 == 0:
            #lr = max(0.000002,args.learning_rate * (0.1 ** (i // 10)))
            #for g in engine.optimizer.param_groups:
                #g['lr'] = lr
        train_loss = []
        train_mape = []
        train_rmse = []
        t1 = time.time()
        for iter, (x, y) in enumerate(dataloader['train_loader']):
            trainx = x[..., :args.in_dim].to(device)
            trainx= trainx.transpose(1, 3)
            trainy = scaler.inverse_transform(y[..., :1].to(device))
            trainy = trainy.transpose(1, 3)
            metrics = engine.train(trainx, trainy[:,0,:,:])
            train_loss.append(metrics[0])
            train_mape.append(metrics[1])
            train_rmse.append(metrics[2])
            if iter % args.print_every == 0 :
                log = 'Iter: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}'
                logger.info(log.format(iter, train_loss[-1], train_mape[-1], train_rmse[-1]))
        t2 = time.time()
        train_time.append(t2-t1)
        #validation
        valid_loss = []
        valid_mape = []
        valid_rmse = []


        s1 = time.time()
        for iter, (x, y) in enumerate(dataloader['val_loader']):
            testx = x[..., :args.in_dim].to(device)
            testx = testx.transpose(1, 3)
            testy = scaler.inverse_transform(y[..., :1].to(device))
            testy = testy.transpose(1, 3)
            metrics = engine.eval(testx, testy[:,0,:,:])
            valid_loss.append(metrics[0])
            valid_mape.append(metrics[1])
            valid_rmse.append(metrics[2])
        s2 = time.time()
        log = 'Epoch: {:03d}, Inference Time: {:.4f} secs'
        logger.info(log.format(i,(s2-s1)))
        val_time.append(s2-s1)
        mtrain_loss = np.mean(train_loss)
        mtrain_mape = np.mean(train_mape)
        mtrain_rmse = np.mean(train_rmse)

        mvalid_loss = np.mean(valid_loss)
        mvalid_mape = np.mean(valid_mape)
        mvalid_rmse = np.mean(valid_rmse)
        his_loss.append(mvalid_loss)

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
        logger.info(log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse, (t2 - t1)))
        torch.save(engine.model.state_dict(), args.save+"_epoch_"+str(i)+"_"+str(round(mvalid_loss,2))+".pth")
    logger.info("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    logger.info("Average Inference Time: {:.4f} secs".format(np.mean(val_time)))

    #testing
    bestid = np.argmin(his_loss)
    engine.model.load_state_dict(torch.load(args.save+"_epoch_"+str(bestid+1)+"_"+str(round(his_loss[bestid],2))+".pth"))


    outputs = []
    targets = []
    for iter, (x, y) in enumerate(dataloader['test_loader']):
        testx = x[..., :args.in_dim].to(device)
        testx = testx.transpose(1,3)
        with torch.no_grad():
            preds = engine.model(testx)[..., -1:].transpose(1,3)
        outputs.append(preds.squeeze(1))
        targets.append(y[..., 0].transpose(1, 2))

    yhat = torch.cat(outputs,dim=0)
    realy = scaler.inverse_transform(torch.cat(targets).to(device))


    logger.info("Training finished")
    logger.info("The valid loss on best model is", str(round(his_loss[bestid],4)))


    report_test(scaler.inverse_transform(yhat).transpose(1, 2), realy.transpose(1, 2))

    torch.save(engine.model.state_dict(), args.checkpoint)



if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    logger.info("Total time spent: {:.4f}".format(t2-t1))
