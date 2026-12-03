import numpy as np


def projection(x, u_max):
    return np.maximum(np.minimum(x, u_max), -u_max)


def grad_f(u, z_t, A, C):
    return A.T @ (A @ u + C @ z_t)


def f(u, z_t, A, C):
    z = A @ u + C @ z_t
    return 0.5 * np.dot(z, z)


def projected_gradient_descent(
    u_0,
    z_t,
    A,
    C,
    u_max,
    epsilon=1e-6,
    MAX_ITERATION=100_000
):
    u_k = projection(u_0, u_max)
    alpha = 1.0 / np.linalg.eigvalsh(A.T @ A).max()
    for _ in range(MAX_ITERATION):
        u_next = projection(u_k - alpha * grad_f(u_k, z_t, A, C), u_max)
        if np.linalg.norm(u_next - u_k) <= epsilon:
            return u_next
        u_k = u_next
    return u_k