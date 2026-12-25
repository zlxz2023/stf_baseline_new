from pathlib import Path
from typing import Dict

import torch
from ..base_tsf_runner import BaseTimeSeriesForecastingRunner

class SimpleTimeSeriesForecastingRunner(BaseTimeSeriesForecastingRunner):
    """
    A Simple Runner for Time Series Forecasting: 
    Selects forward and target features. This runner is designed to handle most cases.

    Args:
        cfg (Dict): Configuration dictionary.
    """

    def __init__(self, cfg: Dict):

        super().__init__(cfg)
        self.forward_features = cfg['MODEL'].get('FORWARD_FEATURES', None)
        self.target_features = cfg['MODEL'].get('TARGET_FEATURES', None)
        self._data_loaders = None
        self.rescale = cfg.get('SCALER', {}).get('PARAM', {}).get('rescale', False)

    def build_scaler(self, cfg: Dict):
        # The shared data loader fits its scaler from the CSV training split.
        return None

    def _get_data_loaders(self, cfg: Dict):
        if self._data_loaders is None:
            from data import get_dataloader

            project_root = Path(__file__).resolve().parents[4]
            dataset_dir = project_root / 'datasets' / cfg['DATASET']['NAME']
            params = cfg['DATASET']['PARAM']
            train_data = cfg['TRAIN']['DATA']
            self._data_loaders = get_dataloader(
                dataset_dir=str(dataset_dir),
                train_val_test_ratio=params['train_val_test_ratio'],
                input_len=params['input_len'],
                output_len=params['output_len'],
                batch_size=train_data['BATCH_SIZE'],
                shuffle=train_data.get('SHUFFLE', True),
                num_workers=train_data.get('NUM_WORKERS', 0),
            )
            self.scaler = self._data_loaders['scaler']
        return self._data_loaders

    def build_train_data_loader(self, cfg: Dict):
        loader = self._get_data_loaders(cfg)['train_loader']
        self.iter_per_epoch = len(loader)
        return loader

    def build_val_data_loader(self, cfg: Dict):
        return self._get_data_loaders(cfg)['val_loader']

    def build_test_data_loader(self, cfg: Dict):
        return self._get_data_loaders(cfg)['test_loader']

    def preprocessing(self, input_data: Dict) -> Dict:
        if not isinstance(input_data, dict):
            history, future = input_data
            input_data = {'inputs': history, 'target': future}

        # The shared loader already normalizes the historical value channel.
        # Normalize the raw target value with the same train-split statistics.
        input_data['target'] = input_data['target'].clone()
        input_data['target'][..., 0] = self.scaler.transform(input_data['target'][..., 0])

        # STID expects day of week in [0, 1), while the shared loader emits 0..6.
        input_data['inputs'] = input_data['inputs'].clone()
        input_data['target'][..., 2] /= 7.0
        input_data['inputs'][..., 2] /= 7.0
        return input_data

    def _inverse_value_scale(self, input_data: Dict) -> Dict:
        input_data['prediction'] = self.scaler.inverse_transform(input_data['prediction'])
        input_data['target'] = self.scaler.inverse_transform(input_data['target'])
        # forward selects only target features for inputs, so every value here
        # is a normalized measurement rather than a calendar feature.
        input_data['inputs'] = self.scaler.inverse_transform(input_data['inputs'])
        return input_data

    def postprocessing(self, input_data: Dict) -> Dict:
        # Preserve the configured training loss and validation scale.
        if self.rescale:
            return self._inverse_value_scale(input_data)
        return input_data

    def test_postprocessing(self, input_data: Dict) -> Dict:
        # Test metrics and exported predictions always use original units,
        # independently of SCALER.PARAM.rescale used during training.
        return self._inverse_value_scale(input_data)

    def select_input_features(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects input features based on the forward features specified in the configuration.

        Args:
            data (torch.Tensor): Input history data with shape [B, L, N, C].

        Returns:
            torch.Tensor: Data with selected features.
        """

        if self.forward_features is not None:
            data = data[:, :, :, self.forward_features]
        return data

    def select_target_features(self, data: torch.Tensor) -> torch.Tensor:
        """
        Selects target features based on the target features specified in the configuration.

        Args:
            data (torch.Tensor): Model prediction data with arbitrary shape.

        Returns:
            torch.Tensor: Data with selected target features and shape [B, L, N, C].
        """

        data = data[:, :, :, self.target_features]
        return data

    def forward(self, data: Dict, epoch: int = None, iter_num: int = None, train: bool = True, **kwargs) -> Dict:
        """
        Performs the forward pass for training, validation, and testing. 

        Args:
            data (Dict): A dictionary containing 'target' (future data) and 'inputs' (history data) (normalized by self.scaler).
            epoch (int, optional): Current epoch number. Defaults to None.
            iter_num (int, optional): Current iteration number. Defaults to None.
            train (bool, optional): Indicates whether the forward pass is for training. Defaults to True.

        Returns:
            Dict: A dictionary containing the keys:
                  - 'inputs': Selected input features.
                  - 'prediction': Model predictions.
                  - 'target': Selected target features.

        Raises:
            AssertionError: If the shape of the model output does not match [B, L, N].
        """

        # Preprocess input data
        future_data, history_data = data['target'], data['inputs']
        history_data = self.to_running_device(history_data)  # Shape: [B, L, N, C]
        future_data = self.to_running_device(future_data)    # Shape: [B, L, N, C]
        batch_size, length, num_nodes, _ = future_data.shape

        # Select input features
        history_data = self.select_input_features(history_data)
        future_data_4_dec = self.select_input_features(future_data)
        
        if not train:
            # For non-training phases, use only temporal features
            future_data_4_dec[..., 0] = torch.empty_like(future_data_4_dec[..., 0])

        # Forward pass through the model
        model_return = self.model(history_data=history_data, future_data=future_data_4_dec, 
                                  batch_seen=iter_num, epoch=epoch, train=train)

        # Parse model return
        if isinstance(model_return, torch.Tensor):
            model_return = {'prediction': model_return}
        if 'inputs' not in model_return:
            model_return['inputs'] = self.select_target_features(history_data)
        if 'target' not in model_return:
            model_return['target'] = self.select_target_features(future_data)

        # Ensure the output shape is correct
        assert list(model_return['prediction'].shape)[:3] == [batch_size, length, num_nodes], \
            "The shape of the output is incorrect. Ensure it matches [B, L, N, C]."

        return model_return
