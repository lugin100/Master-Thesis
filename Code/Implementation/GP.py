import jax
import jax.numpy as jnp
from jax.scipy.linalg import cho_factor, cho_solve, qr

jax.config.update("jax_enable_x64", True)  # Double precision


def solve_Gram_system(k_XX, k_AA, sigma, y):
    K = jnp.kron(k_XX, k_AA)
    K = K + sigma * jnp.eye(K.shape[0])
    cho = cho_factor(K)
    return cho_solve(cho, y)


"""
def solve_Kronecker_Gram_system(k_XX, k_AA, sigma, y):
    Lambda_X, U_X = jnp.linalg.eigh(k_XX)
    Lambda_A, U_A = jnp.linalg.eigh(k_AA)

    Lambda = jnp.kron(jnp.diag(Lambda_X), jnp.diag(Lambda_A))

    U = jnp.kron(U_X, U_A)

    A = U @ jnp.sqrt(Lambda + sigma * jnp.eye(Lambda.shape[0]))
    Q, R = qr(A.mT)
    L = R.mT
    return cho_solve((L, True), y)
"""

"""
def solve_Kronecker_Gram_system(k_XX, k_AA, sigma, y):
    Lambda_X, U_X = jnp.linalg.eigh(k_XX)
    Lambda_A, U_A = jnp.linalg.eigh(k_AA)
    n, m = k_XX.shape[0], k_AA.shape[0]
    Y = jnp.reshape(y, (m, n), order="F")
    res = (U_A.mT @ Y @ U_X).flatten(order="F")

    Lambda = jnp.kron(Lambda_X, Lambda_A)
    res = res / (Lambda + sigma)

    res = (U_A @ jnp.reshape(res, (m, n), order="F") @ U_X.mT).flatten(order="F")

    return res
"""


def solve_Kronecker_Gram_system(A, B, Sigma, y):
    Lambda_A, U_A = jnp.linalg.eigh(A)
    Lambda_B, U_B = jnp.linalg.eigh(B)

    Lambda_A = jnp.clip(Lambda_A, min=0)
    Lambda_B = jnp.clip(Lambda_B, min=0)

    U_A = jnp.diag(jnp.sqrt(Lambda_A)) @ U_A.mT
    U_B_ = jnp.diag(jnp.sqrt(Lambda_B)) @ U_B.mT
    _, R_A = qr(U_A)
    _, R_B = qr(U_B_)
    L = jnp.kron(R_A, R_B).mT
    L = L + 1e-1 * jnp.eye(L.shape[0])
    res = cho_solve((L, True), y)
    return res
