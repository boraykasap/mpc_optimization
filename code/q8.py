import numpy as np
import q7


def mpcpgd(u_prev, z_t, T, A, C, u_max):
    u_k = q7.projected_gradient_descent(
        u_prev,
        z_t,
        A,
        C,
        1.0,
        u_max,
        MAX_ITERATION=1000,
    )
    return u_k
