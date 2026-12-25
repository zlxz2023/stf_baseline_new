import torch
import numpy as np
import argparse
from copy import deepcopy
import time
import os
import sys
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, PROJECT_ROOT)
from data.dataloader import get_dataloader
from utils.sequence_lengths import get_sequence_lengths
from utils.metric import metric
import util
from engine import trainer

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cuda:0',help='')
parser.add_argument('--data',type=str,default='data/METR-LA',help='data path')
parser.add_argument('--adjdata',type=str,default='data/sensor_graph/adj_mx.pkl',help='adj data path')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--snorm', action='store_true', help='enable spatial normalization')
parser.add_argument('--tnorm', action='store_true', help='enable temporal normalization')
parser.add_argument('--input_length',type=int,default=None,help='input sequence length')
parser.add_argument('--seq_length',type=int,default=None,help='output sequence length')
parser.add_argument('--val_ratio', default=0.1, type=float)
parser.add_argument('--test_ratio', default=0.2, type=float)
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--in_dim',type=int,default=2,help='inputs dimension')
parser.add_argument('--num_nodes',type=int,default=207,help='number of nodes')
parser.add_argument('--batch_size',type=int,default=64,help='batch size')
parser.add_argument('--learning_rate',type=float,default=0.001,help='learning rate')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--weight_decay',type=float,default=0.0001,help='weight decay rate')
parser.add_argument('--epochs',type=int,default=100,help='')
parser.add_argument('--print_every',type=int,default=50,help='')
parser.add_argument('--seed',type=int,default=99,help='random seed')
parser.add_argument('--save', type=str, help=argparse.SUPPRESS)
parser.add_argument('--expid', type=int, help=argparse.SUPPRESS)

args = parser.parse_args()
default_input, default_output = get_sequence_lengths(args.data)
if args.input_length is None:
    args.input_length = default_input
if args.seq_length is None:
    args.seq_length = default_output


def main():
    start_time = time.time()
    logger = util.get_gwnet_logger(args.data)
    logger.info("Arguments: %s", args)
    dataset = os.path.basename(os.path.normpath(args.data))
    checkpoint_dir = os.path.join(PROJECT_ROOT, 'runs', 'checkpoints', 'GWNet', dataset)
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = time.strftime('%Y-%m-%d-%H-%M-%S')
    best_path = os.path.join(checkpoint_dir, f"GWNet-{dataset.replace('-', '')}-{timestamp}.pt")
    #set seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    #load data
    device = torch.device(args.device)
    if args.aptonly:
        # Adaptive-only runs do not need a static graph file.
        adj_mx = []
    else:
        sensor_ids, sensor_id_to_ind, adj_mx = util.load_adj(args.adjdata,args.adjtype)
    train_val_test_ratio = [1 - args.val_ratio - args.test_ratio, args.val_ratio, args.test_ratio]
    dataloader = get_dataloader(
        args.data,
        train_val_test_ratio=train_val_test_ratio,
        input_len=args.input_length,
        output_len=args.seq_length,
        batch_size=args.batch_size,
    )
    scaler = dataloader['scaler']
    supports = [torch.tensor(i).to(device) for i in adj_mx]

    if args.randomadj:
        adjinit = None
    else:
        adjinit = supports[0]

    if args.aptonly:
        supports = None


    null_val = 0.0 if dataset in ("METR-LA", "PEMS-BAY") else np.nan
    engine = trainer(scaler, args.in_dim, args.seq_length, args.num_nodes, args.nhid, args.dropout,
                         args.learning_rate, args.weight_decay, device, supports, args.gcn_bool, args.addaptadj,
                         adjinit, snorm_bool=args.snorm, tnorm_bool=args.tnorm, input_len=args.input_length)


    logger.info("start training...")
    best_loss = float('inf')
    best_state = None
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
            trainy = y[..., :1].to(device)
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
            testy = y[..., :1].to(device)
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
        if mvalid_loss < best_loss:
            best_loss = mvalid_loss
            best_epoch = i
            best_state = deepcopy(engine.model.state_dict())

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Train MAPE: {:.4f}, Train RMSE: {:.4f}, Valid Loss: {:.4f}, Valid MAPE: {:.4f}, Valid RMSE: {:.4f}, Training Time: {:.4f}/epoch'
        logger.info(log.format(i, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_mape, mvalid_rmse, (t2 - t1)))
    logger.info("Average Training Time: %.4f secs/epoch", np.mean(train_time))
    logger.info("Average Inference Time: %.4f secs", np.mean(val_time))

    if best_state is None:
        raise RuntimeError("No valid validation loss was recorded.")
    torch.save(best_state, best_path)
    logger.info("Saved best model from epoch %d (valid loss %.4f) to %s", best_epoch, best_loss, best_path)

    # Testing
    engine.model.load_state_dict(best_state)
    del best_state
    engine.model.eval()
    outputs = []
    realy = []

    for iter, (x, y) in enumerate(dataloader['test_loader']):
        testx = x[..., :args.in_dim].to(device)
        testx = testx.transpose(1,3)
        realy.append(y[..., 0].to(device).transpose(1, 2))
        with torch.no_grad():
            preds = engine.model(testx)
        outputs.append(preds.squeeze(-1).transpose(1, 2))

    realy = torch.cat(realy, dim=0)
    yhat = scaler.inverse_transform(torch.cat(outputs, dim=0)[:realy.size(0)])
    for i in range(realy.size(-1)):
        mae, rmse, wmape = metric(yhat[..., i], realy[..., i], null_val)
        logger.info("Horizon %02d, MAE: %.4f, RMSE: %.4f, WMAPE: %.4f", i + 1, mae, rmse, wmape)
    mae, rmse, wmape = metric(yhat, realy, null_val)
    logger.info("All Steps, MAE: %.4f, RMSE: %.4f, WMAPE: %.4f", mae, rmse, wmape)
    logger.info("Total time spent: %.4f", time.time() - start_time)



if __name__ == "__main__":
    main()
