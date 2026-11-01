from utils.Training import train, load_dataset
import gpjax as gpx

config = {
    "run_name": "Baseline-New-Data",
    "data_path": "Experiments/Wave/Data",
    "problem": "Wave",
    "train_data_path": "Train-Data/1024.npz",
    "val_data_path": "Validation-Data/128.npz",
    # Model specification
    "layer_widths": [64, 32, 8],
    "activation_function": "sigmoid",
    "model_init_seed": 9863957,
    # Training
    "optimization_seed": 8439573,
    "lr_peak": 0.2,
    "lr_init": 0.01,
    "lr_end": 0.1,
    "warmup_steps": 25,
    "total_steps": 500,
    "batch_size": 32,
    "val_every": 10,
    "early_stopping_patience": 5,
    "val_batch_size": 32,
}

train_data_path = f"{config['data_path']}/{config['train_data_path']}"
D_train = gpx.SeparableDataset(*load_dataset(train_data_path))

validation_data_path = f"{config['data_path']}/{config['val_data_path']}"
D_val = gpx.SeparableDataset(*load_dataset(validation_data_path))

train(config, D_train, D_val)
