import numpy as np


def mpcfree(z_t, A, C):
    # Given A, C the prediction matrices
    u_star = np.linalg.solve(A.T @ A, -A.T @ (C @ z_t))
    return u_star[:2]
