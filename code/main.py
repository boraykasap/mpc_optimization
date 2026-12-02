import numpy as np
import q1
import q4
import q9


def main():
    z_0 = np.array([1.0, 0.0, 0.0, 0.25])
    sigma = 0.01
    T = 10
    nbr_steps = 200
    u_max = 0.01
    rng = np.random.default_rng(0)
    noise = [sigma * rng.standard_normal(4) for _ in range(nbr_steps)]

    A, C = q1.prediction_matrices(T)

    # q4.run(z_0, A, C, nbr_steps, noise, u_max)
    q9.run(z_0, T, A, C, nbr_steps, noise, u_max)


if __name__ == "__main__":
    main()
