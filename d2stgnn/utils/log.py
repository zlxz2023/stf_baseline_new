import time
from pathlib import Path
import shutil

def clock(func):
    r"""
    time counter
    """
    def clocked(*args, **kw):
        t0 = time.perf_counter()
        result = func(*args, **kw)
        elapsed = time.perf_counter() - t0
        name = func.__name__
        print('[%0.8fs] %s' % (elapsed, name))
        return result
    return clocked

class TrainLogger():
    r"""
    Description:
    -----------
    Logger class. Function:
    - print all training hyperparameter setting
    - print all model    hyperparameter setting
    - save all the python file of model

    Args:
    -----------
    path: str
        Log path
    """

    def __init__(self, model_name, dataset):
        root = Path(__file__).resolve().parents[1]
        path = root / 'log' / time.strftime('%Y-%m-%d-%H-%M-%S')
        path.mkdir(parents=True, exist_ok=True)
        for folder in ('models', 'configs'):
            shutil.copytree(root / folder, path / folder, dirs_exist_ok=True)
        shutil.copyfile(root / 'main.py', path / 'main.py')
        for suffix in ('.pt', '_resume.pt'):
            source = root / 'output' / f'{model_name}_{dataset}{suffix}'
            if source.is_file():
                shutil.copyfile(source, path / source.name)

    def __print(self, dic, note=None, ban=[]):
        print("=============== " + note + " =================")
        for key,value in dic.items():
            if key in ban:
                continue
            print('|%20s:|%20s|' % (key, value))
        print("--------------------------------------------")

    def print_model_args(self, model_args, ban=[]):
        self.__print(model_args, note='model args', ban=ban)

    def print_optim_args(self, optim_args, ban=[]):
        self.__print(optim_args, note='optim args', ban=ban)
