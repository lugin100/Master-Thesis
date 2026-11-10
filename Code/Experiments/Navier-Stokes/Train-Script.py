from utils.Training import train, load_dataset
import gpjax as gpx

config = {
    "run_name": "Matern-52_Deeper",
    "data_path": "Experiments/Navier-Stokes/Data/",
    "problem": "Navier-Stokes",
    "train_data_path": "Train-Data/1000.npz",
    "val_data_path": "Validation-Data/64.npz",
    # Model specification
    "layer_widths": [2, 32, 32, 4],
    "activation_function": "sigmoid",
    "model_init_seed": 76893542,
    # Training
    "optimization_seed": 37128235,
    "lr_peak": 0.2,
    "lr_init": 0.01,
    "lr_end": 0.05,
    "warmup_steps": 50,
    "total_steps": 1000,
    "batch_size": 2,
    "val_every": 50,
    "early_stopping_patience": 6,
    "val_batch_size": 2,
}

train_data_path = f"{config['data_path']}/{config['train_data_path']}"
D_train = gpx.SeparableDataset(*load_dataset(train_data_path))

validation_data_path = f"{config['data_path']}/{config['val_data_path']}"
D_val = gpx.SeparableDataset(*load_dataset(validation_data_path))

train(config, D_train, D_val)
