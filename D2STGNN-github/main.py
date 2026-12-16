import sys
from pathlib import Path
from types import SimpleNamespace
from importlib import import_module

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / "D2STGNN-github"))
from run_baseline import options, load_data

import torch
import time
import yaml
import numpy as np
from baseline_models import spatial_graph
from baseline_reporting import logger, report_test
from models.model import D2STGNN

train_utils = import_module("D2STGNN-github.utils.train")
trainer = import_module("D2STGNN-github.models.trainer").trainer
EarlyStopping = train_utils.EarlyStopping
data_reshaper = train_utils.data_reshaper
load_model = train_utils.load_model


def main():
    torch.set_num_threads(1)
    user = options("D2STGNN")
    train_utils.set_config(user.get("seed", 0))
    dataset_name = user["dataset"]
    path = Path(__file__).parent / "configs" / (dataset_name + ".yaml")
    config = yaml.safe_load(path.read_text(encoding="utf8")) if path.exists() else {}
    for key in ("model_args", "optim_args"):
        config.setdefault(key, {}).update(user.get(key, {}))
    startup = config.setdefault("start_up", {})
    startup.update(user.get("start_up", {}))
    startup["mode"] = "scratch" if user["mode"] == "train" else user["mode"]
    device = torch.device(user["device"])
    model_name = "D2STGNN"
    save_path = Path(user["checkpoint"])
    save_path_resume = save_path.with_name("resume.pth")
    dataloader = load_data(user["data"])
    ds = dataloader["train_loader"].dataset
    scaler = dataloader["scaler"]
    adj_mx = spatial_graph(ds, user["graph"], "doubletransition")
    adj_ori, = spatial_graph(ds, user["graph"], "raw")
    params = config["model_args"]
    params.update(seq_length=ds.input_len, output_len=ds.output_len, num_feat=1,
                  batch_size=user["data"]["batch_size"])
    if ds.output_len % params["gap"] or ds.input_len <= 5 * (params["k_t"] - 1):
        raise ValueError("Check D2STGNN gap and k_t against the configured window lengths")
    config["optim_args"].update(output_seq_len=ds.output_len, seq_length=ds.input_len)
    if "epochs" in user:
        config["optim_args"]["epochs"] = user["epochs"]

# ================================ Hyper Parameters ================================= #
    # model parameters
    model_args  = config['model_args']
    model_args['device']        = device
    model_args['num_nodes']     = adj_mx[0].shape[0]
    model_args['adjs']          = [torch.tensor(i).to(device) for i in adj_mx]
    model_args['adjs_ori']      = torch.tensor(adj_ori).to(device)
    model_args['dataset']       = dataset_name

    # training strategy parametes
    optim_args                  = config['optim_args']
    optim_args['cl_steps']      = optim_args['cl_epochs'] * len(dataloader['train_loader'])
    optim_args['warm_steps']    = optim_args['warm_epochs'] * len(dataloader['train_loader'])
# ============================= Model and Trainer ============================= #
    # log
    logger.info("Model parameters %s", params.keys())
    logger.info("Optimizer parameters %s", optim_args)

    # init the model
    model   = D2STGNN(**model_args).to(device)

    # get a trainer
    engine  = trainer(scaler, model, **optim_args)
    early_stopping = EarlyStopping(optim_args['patience'], save_path)

    # begin training:
    train_time  = []    # training time
    val_time    = []    # validate time

    print("Whole trainining iteration is " + str(len(dataloader['train_loader'])))

    # training init: resume model & load parameters
    mode = config['start_up']['mode']
    assert mode in ['test', 'resume', 'scratch']
    resume_epoch = 0
    if mode == 'test':
        model = load_model(model, save_path)        # resume best
    else:
        if mode == 'resume':
            resume_epoch = config['start_up']['resume_epoch']
            model = load_model(model, save_path_resume)
        else:       # scratch
            resume_epoch = 0
    
    batch_num   = resume_epoch * len(dataloader['train_loader'])     # batch number (maybe used in schedule sampling)

    engine.set_resume_lr_and_cl(resume_epoch, batch_num)
# =============================================================== Training ================================================================= #
    if mode != 'test':
        for epoch in range(resume_epoch + 1, optim_args['epochs']):
            # train a epoch
            time_train_start    = time.time()

            current_learning_rate = engine.optimizer.param_groups[0]['lr']
            train_loss = []
            train_mape = []
            train_rmse = []
            for itera, (x, y) in enumerate(dataloader['train_loader']):
                trainx          = data_reshaper(x, device)
                trainy          = data_reshaper(y, device)
                mae, mape, rmse = engine.train(trainx, trainy, batch_num=batch_num)
                print("{0}: {1}".format(itera, mae), end='\r')
                train_loss.append(mae)
                train_mape.append(mape)
                train_rmse.append(rmse)
                batch_num += 1
            time_train_end      = time.time()
            train_time.append(time_train_end - time_train_start)

            current_learning_rate = engine.optimizer.param_groups[0]['lr']

            if engine.if_lr_scheduler:
                engine.lr_scheduler.step()
            # record history loss
            mtrain_loss = np.mean(train_loss)
            mtrain_mape = np.mean(train_mape)
            mtrain_rmse = np.mean(train_rmse)
# =============================================================== Validation ================================================================= #
            time_val_start      = time.time()
            mvalid_loss, mvalid_mape, mvalid_rmse, = engine.eval(device, dataloader, model_name)
            time_val_end        = time.time()
            val_time.append(time_val_end - time_val_start)

            curr_time   = str(time.strftime("%d-%H-%M", time.localtime()))
            log = 'Current Time: ' + curr_time + ' | Epoch: {:03d} | Train_Loss: {:.4f} | Train_MAPE: {:.4f} | Train_RMSE: {:.4f} | Valid_Loss: {:.4f} | Valid_RMSE: {:.4f} | Valid_MAPE: {:.4f} | LR: {:.6f}'
            logger.info(log.format(epoch, mtrain_loss, mtrain_mape, mtrain_rmse, mvalid_loss, mvalid_rmse, mvalid_mape, current_learning_rate))
            early_stopping(mvalid_loss, engine.model)
            if early_stopping.early_stop:
                logger.info('Early stopping!')
                break
# =============================================================== Test ================================================================= #
            engine.test(model, save_path_resume, device, dataloader, scaler, model_name, loss=engine.loss, dataset_name=dataset_name)

        logger.info("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
        logger.info("Average Inference Time: {:.4f} secs/epoch".format(np.mean(val_time)))
        model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for x, y in dataloader["test_loader"]:
            preds.append(model(data_reshaper(x, device)).transpose(1, 2).cpu())
            labels.append(y[..., 0])
    report_test(scaler.inverse_transform(torch.cat(preds)),
                scaler.inverse_transform(torch.cat(labels)))

if __name__ == '__main__':
    t_start = time.time()
    main()
    t_end   = time.time()
    logger.info("Total time spent: {0}".format(t_end - t_start))
