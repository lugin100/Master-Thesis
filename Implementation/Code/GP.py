import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve


def solve_Kronecker_Gram_system(k_XX, k_AA, sigma, y):
    K = jnp.kron(k_XX, k_AA)
    K = K + sigma * jnp.eye(K.shape[0])
    cho = cho_factor(K)
    return cho_solve(cho, y)
