import numpy as np
import q4
import q8


def simulate(z_0, T, A, C, nbr_steps, noise, u_max):
    U = np.zeros((nbr_steps, 2))
    Z = np.zeros((nbr_steps + 1, 4))
    Z[0] = z_0
    M = np.kron(np.array([[1, 1], [0, 1]]), np.eye(2))
    B = np.kron(np.array([[0], [1]]), np.eye(2))
    alpha = 1.0 / np.linalg.eigvalsh(A.T @ A).max()
    u_prev = np.zeros(2 * T)
    for t in range(nbr_steps):
        u_plan = q8.mpcpgd(u_prev, Z[t], A, C, alpha, u_max)
        U[t] = u_plan[:2]
        Z[t + 1] = M @ Z[t] + B @ U[t] + noise[t]
        u_prev = np.concatenate([u_plan[2:], u_plan[-2:]])
    return U, Z


def run(z_0, T, A, C, nbr_steps, noise, u_max):
    U, Z = simulate(z_0, T, A, C, nbr_steps, noise, u_max)
    q4.plot(U, Z, u_max, ["../results/q9_state_norm.png", "../results/q9_controls.png"])
