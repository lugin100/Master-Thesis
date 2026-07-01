import jax
from jax import numpy as jnp
import wandb
import gpjax as gpx
from gpjax.mean_functions import Zero as zero_mean
from gpjax.kernels import Matern32, DeepKernelFunction
from gpjax import separable_gps
import optax as ox
import os
import equinox as eqx
from pathlib import Path


os.environ["TF_GPU_ALLOCATOR"] = "cuda_malloc_async"  # Reduce VRAM fragmentation
jax.config.update("jax_enable_x64", True)  # Double precision


config = {
    "run_name": "test",
    # Train Data
    "example": "Burgers-Equation",
    "n_A_train": 100,
    "train_data_seed": 13278923,
    "configuration_dim": 4,
    "spatial_dim": 1,
    # Model specification
    "hidden_dim": 32,
    "base_kernel_dim": 4,
    "model_init_seed": 76893542,
    "iterations": 10,
    # Training
    "optimization_seed": 37128235,
    "lr_peak": 0.1,
    "lr_init": 0.001,
    "lr_end": 0.05,
    "warmup_steps": 30,
    "total_steps": 200,
    "batch_size": 50,
}

prefix = f"Data/{config['example']}"


run = wandb.init(
    entity="moml-luis",
    project="PIGO",
    config=config,
)

## Dataset ##


def load_dataset(path):
    r"""Load trajectories from file."""
    data = jnp.load(path)
    ics = jnp.array(data["ics"])
    S_grid = jnp.array(data["S_grid"])
    T_grid = jnp.array(data["T_grid"])
    trajectories = jnp.array(data["trajectories"])
    return ics, S_grid, T_grid, trajectories


train_data_path = Path(f"{prefix}/Train-Data/A={config['n_A_train']}.npz")
A_train, S_train, T_train, trajectories_train = load_dataset(train_data_path)


def make_dataset(ics, T, S, traj):
    A = ics
    B = gpx.cartesian_concatenation(T, S)
    y = jnp.ravel(traj)[:, None]
    return gpx.SeparableDataset(A, B, y)


D = make_dataset(A_train, T_train, S_train, trajectories_train)

## Model Definition ##


class Network(eqx.Module):
    layer1: eqx.nn.Linear
    output_layer: eqx.nn.Linear

    def __init__(
        self, key: jax.Array, *, input_dim: int, inner_dim: int, feature_space_dim: int
    ) -> None:
        key1, key2 = jax.random.split(key)
        self.layer1 = eqx.nn.Linear(input_dim, inner_dim, key=key1)
        self.output_layer = eqx.nn.Linear(inner_dim, feature_space_dim, key=key2)

    def __call__(self, x: jax.Array) -> jax.Array:
        x = self.layer1(x)
        x = jax.nn.relu(x)
        x = self.output_layer(x)
        return x


# Configuration Space
mlp = Network(
    jax.random.key(config["model_init_seed"]),
    input_dim=config["configuration_dim"],
    feature_space_dim=config["base_kernel_dim"],
    inner_dim=config["hidden_dim"],
)
base_kernel = Matern32(active_dims=range(config["base_kernel_dim"]))
kernel = DeepKernelFunction(base_kernel, mlp)
meanf = zero_mean()
configuration_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

# Spatiotemporal space
kernel = Matern32(active_dims=range(config["spatial_dim"] + 1))
meanf = zero_mean()
spatiotemporal_prior = gpx.gps.Prior(mean_function=meanf, kernel=kernel)

prior = separable_gps.SeparablePrior(configuration_prior, spatiotemporal_prior)
likelihood = gpx.likelihoods.Gaussian(num_datapoints=D.n, obs_stddev=0.0)


## Training ##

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


def loss_fn(model, data):
    return -gpx.objectives.separable_conjugate_mll(model, likelihood, data)


opt_prior, history = gpx.fit(
    model=prior,
    objective=loss_fn,
    train_data=D,
    optim=optimizer,
    num_iters=config["total_steps"],
    batch_size=config["batch_size"],
    key=jax.random.key(config["optimization_seed"]),
)
# Can only log after training because gpx.fit is black box that does not allow WandB logging
for i, loss in enumerate(history):
    lr = schedule(i)
    wandb.log({"NLL": loss, "lr": lr, "step": i})

# Save model checkpoint locally and to WandB
checkpoint_path = Path(f"{prefix}/Checkpoints/{config['run_name']}.eqx")
eqx.tree_serialise_leaves(checkpoint_path, opt_prior)
artifact = wandb.Artifact(name=config["run_name"], type="model")
artifact.add_file(local_path=checkpoint_path)
artifact.save()

run.finish()
