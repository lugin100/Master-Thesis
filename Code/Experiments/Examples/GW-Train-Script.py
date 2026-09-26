from utils.Training import train, load_dataset
import gpjax as gpx

config = {
    "run_name": "Even-Deeper-And-More-Patience_22_Phase",
    "data_path": "Experiments/Examples/Data/GW",
    "problem": "GW",
    "mode": "(2, 2)",
    "variable": "Phase",
    "train_data_path": "Train-Data/1024",
    "val_data_path": "Validation-Data/256",
    # Model specification
    "layer_widths": [7, 16, 8, 8, 8],
    "activation_function": "sigmoid",
    "model_init_seed": 7574832,
    # Training
    "optimization_seed": 867736,
    "lr_peak": 0.2,
    "lr_init": 0.01,
    "lr_end": 0.1,
    "warmup_steps": 10,
    "total_steps": 400,
    "batch_size": 128,
    "val_every": 10,
    "early_stopping_patience": 8,
    "val_batch_size": 128,
}

train_data_path = f"{config['data_path']}/{config['train_data_path']}/{config['mode']}-{config['variable']}.npz"
D_train = gpx.SeparableDataset(*load_dataset(train_data_path))

validation_data_path = f"{config['data_path']}/{config['val_data_path']}/{config['mode']}-{config['variable']}.npz"
D_val = gpx.SeparableDataset(*load_dataset(validation_data_path))

train(config, D_train, D_val)
