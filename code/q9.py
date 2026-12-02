import numpy as np
import q4
import q8


def simulate(z_0, T, A, C, nbr_steps, noise, u_max):
    U = np.zeros((nbr_steps, 2))
    Z = np.zeros((nbr_steps + 1, 4))
    Z[0] = z_0
    M = np.kron(np.array([[1, 1], [0, 1]]), np.eye(2))
    B = np.kron(np.array([[0], [1]]), np.eye(2))
    u_prev = np.zeros(2 * T)
    for t in range(nbr_steps):
        u_prev = q8.mpcpgd(u_prev, Z[t], T, A, C, u_max)
        U[t] = [u_prev[0], u_prev[1]]
        Z[t + 1] = M @ Z[t] + B @ U[t] + noise[t]
    return U, Z


def run(z_0, T, A, C, nbr_steps, noise, u_max):
    U, Z = simulate(z_0, T, A, C, nbr_steps, noise, u_max)
    q4.plot(U, Z, u_max, ["../results/q9_controls.png", "../results/q9_state_norm.png"])
