import jax
from jax import numpy as jnp
import wandb
import gpjax as gpx
import optax as ox
import os
from pathlib import Path
from utils.Model import make_model, save_model
from copy import deepcopy

os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"  # Reduce VRAM fragmentation
jax.config.update("jax_enable_x64", True)  # Double precision


config = {
    "run_name": "With-Early-Stopping",
    "data_path": "Experiments/Examples/Data/Navier-Stokes",
    "problem": "Navier-Stokes",
    "train_data_path": "Train-Data/n_P_train=5000.npz",
    "val_data_path": "Validation-Data/n_P_val=100.npz",
    # Model specification
    "layer_widths": [2, 32, 4],
    "activation_function": "relu",
    "model_init_seed": 76893542,
    # Training
    "optimization_seed": 37128235,
    "lr_peak": 0.6,
    "lr_init": 0.01,
    "lr_end": 0.3,
    "warmup_steps": 100,
    "total_steps": 5000,
    "batch_size": 2,
    "val_every": 50,
    "early_stopping_patience": 15,
}


def load_dataset(path, P_max=None):
    r"""Load separable dataset from .npz file at specified path."""
    data = jnp.load(Path(path))
    P = jnp.array(data["P"])
    X = jnp.array(data["X"])
    y = jnp.array(data["y"])
    if P_max is not None:
        y = y.reshape(len(P), len(X))[:P_max].reshape(-1, 1)
        P = P[:P_max]
    return P, X, y


def train(config, D_train, D_val):
    with wandb.init(project="PIGO", config=config) as run:
        # Validation set batches by slicing
        P_val, X_val, y_val = D_val.A, D_val.B, D_val.y
        P_val_batches = P_val.reshape(-1, config["val_batch_size"], *P_val.shape[1:])
        y_val_batches = y_val.reshape(-1, config["val_batch_size"], X_val.shape[0])
        val_batches = [
            gpx.SeparableDataset(
                P_val_batches[i], X_val, y_val_batches[i].reshape(-1, 1)
            )
            for i in range(len(P_val_batches))
        ]

        ## Model Definition ##
        model = make_model(config)

        ## Loss Function ##
        def loss_fn(model, data):
            likelihood = gpx.likelihoods.Gaussian(
                num_datapoints=data.n, obs_stddev=0.01
            )
            return (
                -gpx.objectives.separable_conjugate_mll(model, likelihood, data)
                / data.n
            )

        ## Optimization ##
        schedule = ox.warmup_cosine_decay_schedule(
            init_value=config["lr_init"],
            peak_value=config["lr_peak"],
            end_value=config["lr_end"],
            warmup_steps=config["warmup_steps"],
            decay_steps=config["total_steps"] - config["warmup_steps"],
        )
        optimizer = ox.chain(
            ox.clip(1.0),
            ox.adamw(learning_rate=schedule),
        )

        last_val_step = 0
        val_steps = range(
            config["val_every"],
            config["total_steps"],
            config["val_every"],
        )
        optimization_key = jax.random.key(config["optimization_seed"])
        keys = jax.random.split(optimization_key, len(val_steps))
        best_loss = 1000000

        ## Training Loop ##
        for next_val_step, key in zip(val_steps, keys):
            steps = next_val_step - last_val_step
            model, losses = gpx.fit(
                model=model,
                objective=loss_fn,
                train_data=D_train,
                optim=optimizer,
                num_iters=steps,
                batch_size=config["batch_size"],
                key=key,
            )

            ## Validation ##
            val_losses = [loss_fn(model, val_batch) for val_batch in val_batches]
            validation_loss = sum(val_losses) / len(val_losses)

            ## Logging ##
            for local_step, loss in enumerate(losses):
                step = last_val_step + local_step
                lr = schedule(step)
                wandb.log({"train/NLL": loss, "lr": lr, "step": step})
            wandb.log({"val/NLL": validation_loss})

            ## Early stopping ##
            if validation_loss <= best_loss:
                best_model = deepcopy(model)
                best_loss = validation_loss
                patience_counter = 0
                print(f"New best model with validation loss {validation_loss}")
            else:
                patience_counter += 1
            if patience_counter >= config["early_stopping_patience"]:
                break
            last_val_step = next_val_step

        ## Checkpoint saving ##
        checkpoint_path = Path(
            f"{config['data_path']}/Checkpoints/{config['run_name']}.eqx"
        )
        save_model(checkpoint_path, config, best_model, config["run_name"])
        run.finish()


# sweep_config = {
#    "method": "bayes",
#    "metric": {"goal": "minimize", "name": "NLL"},
#    "parameters": {"batch_size": {"min": 69, "max": 128}},
# }

# sweep_id = wandb.sweep(sweep=sweep_config, project="PIGO")

# wandb.agent(sweep_id, function=main, count=5)
if __name__ == "__main__":
    train(config)
