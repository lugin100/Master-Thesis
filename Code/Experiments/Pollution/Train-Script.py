from utils.Training import train, load_dataset
import gpjax as gpx

config = {
    "run_name": "Test",
    "data_path": "Experiments/Pollution/Data",
    "problem": "Groundwater-Pollution",
    "train_data_path": "Train-Data/100-ic-values.npz",
    "val_data_path": "Validation-Data/128-ic-values.npz",
    # Model specification
    "layer_widths": [250, 128, 64, 32, 16, 8],
    "activation_function": "sigmoid",
    "model_init_seed": 946290547,
    # Training
    "optimization_seed": 7493957,
    "lr_peak": 0.2,
    "lr_init": 0.01,
    "lr_end": 0.1,
    "warmup_steps": 40,
    "total_steps": 400,
    "batch_size": 64,
    "val_every": 10,
    "early_stopping_patience": 10,
    "val_batch_size": 64,
}

train_data_path = f"{config['data_path']}/{config['train_data_path']}"
D_train = gpx.SeparableDataset(*load_dataset(train_data_path))

validation_data_path = f"{config['data_path']}/{config['val_data_path']}"
D_val = gpx.SeparableDataset(*load_dataset(validation_data_path))

train(config, D_train, D_val)
