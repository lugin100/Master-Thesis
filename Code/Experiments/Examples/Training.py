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
    "run_name": "P_5000-baseline",
    # Train Data
    "example": "Navier-Stokes",
    "n_P_train": 5000,
    "configuration_dim": 2,
    "spatial_dim": 2,
    # Model specification
    "hidden_dim": 32,
    "base_kernel_dim": 4,
    "model_init_seed": 76893542,
    # Training
    "optimization_seed": 37128235,
    "lr_peak": 0.6,
    "lr_init": 0.01,
    "lr_end": 0.3,
    "warmup_steps": 100,
    "total_steps": 500,
    "batch_size": 2,
}

prefix = f"Data/{config['example']}"


## Dataset ##


def load_dataset(path):
    r"""Load trajectories from file."""
    data = jnp.load(path)
    P = jnp.array(data["P"])
    X = jnp.array(data["X"])
    y = jnp.array(data["y"])
    return P, X, y


def main():
    with wandb.init(project="PIGO", config=config) as run:
        ## Data loading ##
        train_data_path = Path(
            f"{prefix}/Train-Data/n_P_train={config['n_P_train']}.npz"
        )
        P_train, X_train, y_train = load_dataset(train_data_path)
        D = gpx.SeparableDataset(P_train, X_train, y_train.reshape(-1, 1))

        ## Model Definition ##
        prior = make_model(wandb.config)
        likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.01)

        ## Loss Function ##
        def loss_fn(model, data):
            return (
                -gpx.objectives.separable_conjugate_mll(model, likelihood, data)
                / data.n
            )

        ## Optimization ##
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

        ## Training ##
        opt_prior, history = gpx.fit(
            model=prior,
            objective=loss_fn,
            train_data=D,
            optim=optimizer,
            num_iters=wandb.config["total_steps"],
            batch_size=wandb.config["batch_size"],
            key=jax.random.key(wandb.config["optimization_seed"]),
        )

        ## Logging ##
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
if __name__ == "__main__":
    main()
