import jax
from jax import numpy as jnp
import wandb
import gpjax as gpx
import optax as ox
import os
from pathlib import Path
from Model import make_model, save_model


os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"  # Reduce VRAM fragmentation
jax.config.update("jax_enable_x64", True)  # Double precision


config = {
    "run_name": "A_100-baseline",
    # Train Data
    "example": "Navier-Stokes",
    "n_A_train": 100,
    "train_data_seed": 89409272,
    "configuration_dim": 3,
    "spatial_dim": 2,
    # Model specification
    "hidden_dim": 16,
    "base_kernel_dim": 3,
    "model_init_seed": 76893542,
    # Training
    "optimization_seed": 37128235,
    "lr_peak": 0.6,
    "lr_init": 0.01,
    "lr_end": 0.3,
    "warmup_steps": 70,
    "total_steps": 200,
    "batch_size": 2,
}

prefix = f"Data/{config['example']}"


## Dataset ##


def load_dataset(path):
    r"""Load trajectories from file."""
    data = jnp.load(path)
    A = jnp.array(data["A"])
    S_grid = jnp.array(data["S_grid"])
    T_grid = jnp.array(data["T_grid"])
    trajectories = jnp.array(data["trajectories"])
    return A, S_grid, T_grid, trajectories


train_data_path = Path(f"{prefix}/Train-Data/A={config['n_A_train']}.npz")
A_train, S_train, T_train, trajectories_train = load_dataset(train_data_path)


def make_dataset(A, T, S, traj):
    print(S.shape)
    S = jnp.ravel(S)
    B = gpx.cartesian_concatenation(T, S)
    y = jnp.ravel(traj)[:, None]
    return gpx.SeparableDataset(A, B, y)


D = make_dataset(A_train, T_train, S_train, trajectories_train)

likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.01)


def loss_fn(model, data):
    return -gpx.objectives.separable_conjugate_mll(model, likelihood, data) / data.n


def main():
    with wandb.init(project="PIGO", config=config) as run:
        ## Model Definition ##
        prior = make_model(wandb.config)

        ## Training ##

        schedule = ox.warmup_cosine_decay_schedule(
            init_value=wandb.config["lr_init"],
            peak_value=wandb.config["lr_peak"],
            end_value=wandb.config["lr_end"],
            warmup_steps=wandb.config["warmup_steps"],
            decay_steps=wandb.config["total_steps"] - wandb.config["warmup_steps"],
        )
        optimizer = ox.chain(
            ox.clip(1.0),
            ox.adamw(learning_rate=schedule),
        )

        opt_prior, history = gpx.fit(
            model=prior,
            objective=loss_fn,
            train_data=D,
            optim=optimizer,
            num_iters=wandb.config["total_steps"],
            batch_size=wandb.config["batch_size"],
            key=jax.random.key(wandb.config["optimization_seed"]),
        )
        # Can only log after training because gpx.fit is black box that does not allow WandB logging
        for i, loss in enumerate(history):
            lr = schedule(i)
            wandb.log({"NLL": loss, "lr": lr, "step": i})

        checkpoint_path = Path(f"{prefix}/Checkpoints/{config['run_name']}.eqx")
        save_model(checkpoint_path, config, opt_prior, config["run_name"])

        run.finish()


# sweep_config = {
#    "method": "bayes",
#    "metric": {"goal": "minimize", "name": "NLL"},
#    "parameters": {"batch_size": {"min": 69, "max": 128}},
# }

# sweep_id = wandb.sweep(sweep=sweep_config, project="PIGO")

# wandb.agent(sweep_id, function=main, count=5)
main()
