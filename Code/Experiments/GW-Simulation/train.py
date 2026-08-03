from utils.Training import train
from helper import load_dataset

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


train_data_path = f"{config['train_data_path']}"
D_train = load_dataset(train_data_path, P_max=config["n_P_train"])

validation_data_path = f"{config['val_data_path']}"
D_val = load_dataset(validation_data_path, P_max=config["n_P_val"])

train(config, D_train, D_val)
