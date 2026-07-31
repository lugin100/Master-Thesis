from pathlib import Path
from utils.Training import train
from jax import numpy as jnp
import gpjax as gpx

config = {
    "run_name": "test",
    "data_path": "Experiments/GW-Simulation",
    "problem": "GW",
    "train_data_path": "Datasets/Training.npz",
    "val_data_path": "Datasets/Validation.npz",
    "n_P_train": 5000,
    "n_P_val": 256,
    # Model specification
    "layer_widths": [10, 32, 4],
    "activation_function": "relu",
    "model_init_seed": 824948924,
    # Training
    "optimization_seed": 89128239,
    "lr_peak": 0.6,
    "lr_init": 0.01,
    "lr_end": 0.3,
    "warmup_steps": 100,
    "total_steps": 5000,
    "batch_size": 16,
    "val_batch_size": 16,
    "val_every": 50,
    "early_stopping_patience": 15,
}


def load_dataset(path, P_max=None):
    r"""Load trajectories from file."""
    data = jnp.load(path)
    P = jnp.array(data["P"])
    X = jnp.array(data["X"])
    y = jnp.array(data["y_plus"])
    if P_max is not None:
        y = y.reshape(len(P), len(X))[:P_max].reshape(-1, 1)
        P = P[:P_max]
    D = gpx.SeparableDataset(P, X, y)
    return D


train_data_path = Path(f"{config['train_data_path']}")
D_train = load_dataset(train_data_path, P_max=config["n_P_train"])

validation_data_path = Path(f"{config['val_data_path']}")
D_val = load_dataset(validation_data_path, P_max=config["n_P_val"])

train(config, D_train, D_val)
