import equinox as eqx
import jax
import jax.nn
from typing import List, Callable
import gpjax as gpx
from gpjax.mean_functions import Zero as zero_mean
from gpjax.kernels import (
    Matern12,
    Matern32,
    Matern52,
    DeepKernelFunction,
    RBF,
    Linear,
)

from gpjax import separable_gps
import wandb
import json

jax.config.update("jax_enable_x64", True)


class Network(eqx.Module):
    activation: Callable = eqx.field(static=True)
    layers: List[eqx.Module]

    def __init__(
        self, key: jax.Array, layer_widths: List[int], activation_function: str
    ):
        # Parse activation function
        try:
            self.activation = getattr(jax.nn, activation_function)
        except AttributeError:
            raise ValueError(
                f"Activation function '{activation_function}' not found in jax.nn. "
                f"Try 'relu', 'sigmoid', 'tanh', 'gelu', 'leaky_relu', etc."
            )

        # Initialize layers
        self.layers = []
        for i in range(len(layer_widths) - 1):
            key, layer_key = jax.random.split(key)
            self.layers.append(
                eqx.nn.Linear(layer_widths[i], layer_widths[i + 1], key=key)
            )

    def __call__(self, x: jax.Array) -> jax.Array:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x


def get_spatiotemporal_kernel(config):
    r"""Defines the kernel for spatiotemporal space, depending on the problem"""

    problem = config["problem"]
    if problem == "Burgers-Equation":
        return Matern52(active_dims=[0, 1])
    if problem == "Navier-Stokes":
        return RBF(active_dims=[0, 1, 2]) * Linear(active_dims=[0, 1, 2]) + Matern12(
            active_dims=[1, 2]
        )
    if problem == "GW":
        return RBF(active_dims=[0])
    if problem == "Groundwater-Pollution":
        #        return PoweredExponential(active_dims=[0, 1, 2], power=jnp.array([1.]), n_dims=3, lengthscale=0.1)
        return RBF(active_dims=[0, 1, 2])
    if problem == "Wave":
        return Matern52(active_dims=[0, 1])
    else:
        raise ValueError(f"Problem {problem} unknown")


def get_parameter_kernel(config):
    r"""Defines the kernel for parameter space, depending on the problem"""
    kernel_dim = config["layer_widths"][-1]
    return Matern32(active_dims=list(range(kernel_dim)))


def make_model(config):
    # Configuration Space
    mlp = Network(
        jax.random.key(config["model_init_seed"]),
        config["layer_widths"],
        config["activation_function"],
    )
    base_kernel = get_parameter_kernel(config)
    kernel_P = DeepKernelFunction(base_kernel, mlp)
    meanf_P = zero_mean()
    prior_P = gpx.gps.Prior(mean_function=meanf_P, kernel=kernel_P)

    # Spatiotemporal space
    kernel_X = get_spatiotemporal_kernel(config)
    meanf_X = zero_mean()
    prior_X = gpx.gps.Prior(mean_function=meanf_X, kernel=kernel_X)

    prior = separable_gps.SeparablePrior(prior_P, prior_X)
    return prior


def save_model(path, hyperparams, model, run_name):
    """Save model checkpoint locally and to WandB"""
    with open(path, "wb") as f:
        hyperparam_str = json.dumps(hyperparams)
        f.write((hyperparam_str + "\n").encode())
        eqx.tree_serialise_leaves(f, model)
        artifact = wandb.Artifact(name=run_name, type="model")
        artifact.add_file(local_path=path)
        artifact.save()


def load_model(path):
    with open(path, "rb") as f:
        config = json.loads(f.readline().decode())
        model = make_model(config)
        return eqx.tree_deserialise_leaves(f, model)
