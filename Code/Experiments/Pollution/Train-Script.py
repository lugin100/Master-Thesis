from utils.Training import train, load_dataset
import gpjax as gpx

config = {
    "run_name": "More-Data-RBF",
    "data_path": "Experiments/Pollution/Data",
    "problem": "Groundwater-Pollution",
    "train_data_path": "Train-Data/1000-ic-values.npz",
    "val_data_path": "Validation-Data/128-ic-values.npz",
    # Model specification
    "layer_widths": [400, 128, 32, 8],
    "activation_function": "sigmoid",
    "model_init_seed": 946290436,
    # Training
    "optimization_seed": 7493996,
    "lr_peak": 0.1,
    "lr_init": 0.01,
    "lr_end": 0.05,
    "warmup_steps": 80,
    "total_steps": 2000,
    "batch_size": 4,
    "val_every": 50,
    "early_stopping_patience": 10,
    "val_batch_size": 4,
}

train_data_path = f"{config['data_path']}/{config['train_data_path']}"
D_train = gpx.SeparableDataset(*load_dataset(train_data_path))

validation_data_path = f"{config['data_path']}/{config['val_data_path']}"
D_val = gpx.SeparableDataset(*load_dataset(validation_data_path))

train(config, D_train, D_val)
