import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve, qr


def solve_Gram_system(k_XX, k_AA, sigma, y):
    K = jnp.kron(k_XX, k_AA)
    K = K + sigma * jnp.eye(K.shape[0])
    cho = cho_factor(K)
    return cho_solve(cho, y)


def solve_Kronecker_Gram_system(k_XX, k_AA, sigma, y):
    Lambda_X, U_X = jnp.linalg.eigh(k_XX)
    Lambda_A, U_A = jnp.linalg.eigh(k_AA)

    Lambda = jnp.kron(jnp.diag(Lambda_X), jnp.diag(Lambda_A))

    U = jnp.kron(U_X, U_A)

    A = U @ jnp.sqrt(Lambda + sigma * jnp.eye(Lambda.shape[0]))
    Q, R = qr(A.mT)
    L = R.mT
    return cho_solve((L, True), y)
