
import logging
import numpy as np
import torch
import torch.optim as optim
from torchinfo.torchinfo import summary

from d2stgnn.utils.train import save_model
from utils.metric import metric
from .losses import masked_mae, masked_rmse, masked_mape


def masked_mape_np(y_true, y_pred, null_val=np.nan):
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            mask = np.not_equal(y_true, null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype('float32'), y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100


class trainer():
    def __init__(self, scaler, model, logger=None, **optim_args):
        self.logger = logger or logging.getLogger(__name__)
        self.model  = model         # init model
        self.train_null_val = optim_args.get('train_null_val', 0.0)
        self.scaler = scaler        # data scaler
        self.output_seq_len = optim_args['output_seq_len']  # output sequence length
        self.print_model_structure = optim_args['print_model']

        # training strategy parametes
        ## adam optimizer
        self.lrate  =  optim_args['lrate']
        self.wdecay = optim_args['wdecay']
        self.eps    = optim_args['eps']
        ## learning rate scheduler
        self.if_lr_scheduler    = optim_args['lr_schedule']
        self.lr_sche_steps      = optim_args['lr_sche_steps']
        self.lr_decay_ratio     = optim_args['lr_decay_ratio']
        ## curriculum learning
        self.if_cl          = optim_args['if_cl']
        self.cl_steps       = optim_args['cl_steps']
        self.cl_len = 0 if self.if_cl else self.output_seq_len
        ## warmup
        self.warm_steps     = optim_args['warm_steps']

        # Adam optimizer
        self.optimizer      = optim.Adam(self.model.parameters(), lr=self.lrate, weight_decay=self.wdecay, eps=self.eps)
        # learning rate scheduler
        self.lr_scheduler   = torch.optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=self.lr_sche_steps, gamma=self.lr_decay_ratio) if self.if_lr_scheduler else None

        # loss
        self.loss   = masked_mae
        self.clip   = 5             # gradient clip

    def set_resume_lr_and_cl(self, epoch_num, batch_num):
        if batch_num == 0:
            return
        else:
            for _ in range(batch_num):
                # curriculum learning
                if _ < self.warm_steps:   # warmupping
                    self.cl_len = self.output_seq_len
                elif _ == self.warm_steps:
                    # init curriculum learning
                    self.cl_len = 1
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.lrate
                else:
                    # begin curriculum learning
                    if (_ - self.warm_steps) % self.cl_steps == 0 and self.cl_len < self.output_seq_len:
                        self.cl_len += int(self.if_cl)
            self.logger.info('Resume epoch %d, learning rate %s, curriculum length %d',
                             epoch_num, self.lrate, self.cl_len)

    def print_model(self, input, **kwargs):
        if self.print_model_structure and int(kwargs['batch_num'])==0:
            self.logger.info('%s', summary(self.model, input_data=input, verbose=0))
            parameter_num = 0
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.logger.info('%s %s', name, param.shape)
                tmp = 1
                for _ in param.shape:
                    tmp = tmp*_
                parameter_num += tmp
            self.logger.info('Parameter count %d', parameter_num)

    def train(self, input, real_val, **kwargs):
        self.model.train()
        self.optimizer.zero_grad()

        self.print_model(input, **kwargs)

        output  = self.model(input)
        output  = output.transpose(1,2)

        # curriculum learning
        if kwargs['batch_num'] < self.warm_steps:   # warmupping
            self.cl_len = self.output_seq_len
        elif kwargs['batch_num'] == self.warm_steps:
            # init curriculum learning
            self.cl_len = 1
            for param_group in self.optimizer.param_groups:
                param_group["lr"] = self.lrate
            self.logger.info('Starting curriculum learning, learning rate %s', self.lrate)
        else:
            # begin curriculum learning
            if (kwargs['batch_num'] - self.warm_steps) % self.cl_steps == 0 and self.cl_len <= self.output_seq_len:
                self.cl_len += int(self.if_cl)
        # The shared loader leaves the target in original units.
        predict = self.scaler.inverse_transform(output)
        mae_loss = self.loss(predict[:, :self.cl_len], real_val[:, :self.cl_len], self.train_null_val)
        mae_loss.backward()

        # gradient clip and optimization
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()

        # metrics
        mape = masked_mape(predict,real_val,0.0)
        rmse = masked_rmse(predict,real_val,0.0)
        return mae_loss.item(), mape.item(), rmse.item()

    @torch.no_grad()
    def eval(self, device, dataloader, model_name):
        self.model.eval()
        scores = []
        sizes = []
        for x, y in dataloader['val_loader']:
            output = self.model(x.to(device)).transpose(1, 2)
            predict = self.scaler.inverse_transform(output)
            real_val = y[..., 0].to(device)
            scores.append((
                self.loss(predict, real_val, 0.0).item(),
                masked_mape(predict, real_val, 0.0).item(),
                masked_rmse(predict, real_val, 0.0).item(),
            ))
            sizes.append(x.size(0))
        return np.average(scores, axis=0, weights=sizes)

    @torch.no_grad()
    def test(self, model, save_path_resume, device, dataloader, scaler, model_name, save=True):
        model.eval()
        outputs, targets = [], []
        for x, y in dataloader['test_loader']:
            outputs.append(model(x.to(device)).cpu())
            targets.append(y[..., 0].transpose(1, 2))
        yhat = scaler.inverse_transform(torch.cat(outputs, dim=0))
        realy = torch.cat(targets, dim=0)

        for i in range(yhat.size(2)):
            # mae, rmse, wmape = metric(yhat[:, :, i], realy[:, :, i])
            mae, rmse, wmape = metric(yhat[:, :, i], realy[:, :, i], null_val=self.train_null_val)
            self.logger.info(f'Test horizon {i + 1} MAE = {mae:.5f}, RMSE = {rmse:.5f}, WMAPE = {wmape:.5f}')
        # mae, rmse, wmape = metric(yhat, realy)
        mae, rmse, wmape = metric(yhat, realy, null_val=self.train_null_val)
        self.logger.info(f'Test All Steps MAE = {mae:.5f}, RMSE = {rmse:.5f}, WMAPE = {wmape:.5f}')

        if save:
            save_model(model, save_path_resume)
