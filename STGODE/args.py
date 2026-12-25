import argparse
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', '--filename', dest='filename', default='PEMS04')
    parser.add_argument('--num-gpu', type=int, default=0)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--train-ratio', type=float)
    parser.add_argument('--valid-ratio', type=float)
    parser.add_argument('--his-length', type=int)
    parser.add_argument('--pred-length', type=int)
    parser.add_argument('--steps-per-day', type=int)
    parser.add_argument('--sigma1', type=float, help='sigma for the semantic matrix')
    parser.add_argument('--thres1', type=float, help='threshold for the semantic matrix')
    parser.add_argument('--lr', type=float, default=2e-3)
    parser.add_argument('--log', action='store_true', help='legacy flag, file logging is always enabled')
    args = parser.parse_args(argv)

    configs = {p.stem.lower(): p for p in Path(__file__).resolve().with_name('configs').glob('*.yaml')}
    name = args.filename.lower()
    path = configs.get('pems-bay' if name == 'pemsbay' else name)
    if path is None:
        parser.error(f"Unknown dataset {args.filename}. Available datasets: {', '.join(sorted(configs))}")
    with path.open(encoding='utf-8') as f:
        config = yaml.safe_load(f)
    args.filename = path.stem
    data = config['data']
    args.dataset_dir = PROJECT_ROOT / data['dataset_dir']
    args.adj = config['graph']['adj']
    args.shuffle = data['shuffle']
    args.num_workers = data['num_workers']
    train, valid, _ = data['train_val_test_ratio']
    defaults = dict(train_ratio=train, valid_ratio=valid, his_length=data['input_len'],
                    pred_length=data['output_len'], batch_size=data['batch_size'],
                    **config['model_args'])
    for key, value in defaults.items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    if min(args.train_ratio, args.valid_ratio) <= 0 or args.train_ratio + args.valid_ratio >= 1:
        parser.error('Training and validation ratios must be positive and sum to less than 1')
    if min(args.his_length, args.pred_length, args.steps_per_day, args.batch_size, args.sigma1) <= 0:
        parser.error('Window lengths, steps per day, batch size and sigma1 must be positive')
    return args
