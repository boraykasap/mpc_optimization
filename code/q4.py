import numpy as np
import matplotlib.pyplot as plt
import q3


def simulate(z_0, A, C, nbr_steps, noise):
    U = np.zeros((nbr_steps, 2))
    Z = np.zeros((nbr_steps + 1, 4))
    Z[0] = z_0
    M = np.kron(np.array([[1, 1], [0, 1]]), np.eye(2))
    B = np.kron(np.array([[0], [1]]), np.eye(2))
    for t in range(nbr_steps):
        U[t] = q3.mpcfree(Z[t], A, C)
        Z[t + 1] = M @ Z[t] + B @ U[t] + noise[t]
    return U, Z


def plot(U, Z, u_max, figure_paths):
    t_z = np.arange(Z.shape[0])
    t_u = np.arange(U.shape[0])

    plt.rcParams.update(
        {"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}
    )

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogy(t_z, np.linalg.norm(Z, axis=1), color="#257de0", linewidth=1.5)
    ax.set_xlabel("time step $t$")
    ax.set_ylabel(r"$\|z_t\|$")
    ax.grid(True, which="major", color="0.9", linewidth=0.8)
    fig.tight_layout()
    # fig.savefig("../results/q4_state_norm.png")
    fig.savefig(figure_paths[0])

    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.semilogy(t_u, np.max(np.abs(U), axis=1), color="#257de0", linewidth=1.5)
    ax.axhline(u_max, color="0.35", linestyle="--", linewidth=1)
    ax.text(
        1.01,
        u_max,
        r"$u_{\max}$",
        transform=ax.get_yaxis_transform(),
        ha="left",
        va="center",
        color="0.35",
    )
    ax.set_xlabel("time step $t$")
    ax.set_ylabel(r"$\|u_t\|_\infty$")
    ax.grid(True, which="major", color="0.9", linewidth=0.8)
    fig.tight_layout()
    # fig.savefig("../results/q4_controls.png")
    fig.savefig(figure_paths[1])

    # fig, ax = plt.subplots(figsize=(5, 3.5))
    # x_t = [elem[0] for elem in Z]
    # y_t = [elem[1] for elem in Z]
    # colors = np.linspace(0, 1, len(x_t))
    # ax.scatter(x_t, y_t, c=colors, cmap="coolwarm")
    #
    # fig, ax = plt.subplots(figsize=(5, 3.5))
    # x_t = [elem[1] for elem in Z]
    # y_t = [elem[2] for elem in Z]
    # colors = np.linspace(0, 1, len(x_t))
    # ax.scatter(x_t, y_t, c=colors, cmap="coolwarm")

    plt.show()


def run(z_0, A, C, nbr_steps, noise, u_max):
    U, Z = simulate(z_0, A, C, nbr_steps, noise)
    plot(U, Z, u_max, ["../results/q4_state_norm.png", "../results/q4_controls.png"])
