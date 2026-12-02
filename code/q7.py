import numpy as np


def projection(x, u_max):
    # proj_x = np.zeros(len(x))
    # for i, x_i in enumerate(x):
    #     if x_i >= u_max:
    #         proj_x[i] = u_max
    #     elif x_i <= -u_max:
    #         proj_x[i] = -u_max
    #     else:
    #         proj_x[i] = x_i
    # return proj_x
    return np.maximum(np.minimum(x, u_max), -u_max)


def grad_f(u, z_t, A, C):
    return A.T @ (A @ u + C @ z_t)


def f(u, z_t, A, C):
    z = A @ u + C @ z_t
    return 0.5 * np.dot(z, z)


def line_search(
    u_k,
    z_t,
    A,
    C,
    grad_f_u_k,
    u_max,
    alpha_bar,
    rho=0.5,
    c=1e-4,
    MAX_ITER=10,
):
    norm_squared = np.dot(grad_f_u_k, grad_f_u_k)
    alpha = alpha_bar
    for _ in range(MAX_ITER):
        if (
            f(u_k, z_t, A, C)
            - f(projection(u_k - alpha * grad_f_u_k, u_max), z_t, A, C)
            >= c * alpha * norm_squared
        ):
            return alpha
        alpha *= rho
    return alpha


def projected_gradient_descent(
    u_0,
    z_t,
    A,
    C,
    alpha_bar,
    u_max,
    rho=0.5,
    c=1e-4,
    epsilon=1e-6,
    MAX_ITERATION=100,
):
    u_k = u_0
    for _ in range(MAX_ITERATION):
        grad_f_u_k = grad_f(u_k, z_t, A, C)
        if np.linalg.norm(grad_f_u_k) <= epsilon:
            return u_k
        alpha = line_search(u_k, z_t, A, C, grad_f_u_k, u_max, alpha_bar, rho, c)
        u_k = projection(u_k - alpha * grad_f_u_k, u_max)

    return u_k
