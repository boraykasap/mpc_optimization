import numpy as np
import q7


def mpcpgd(u_prev, z_t, A, C, alpha, u_max):
    u_k = q7.projected_gradient_descent(
        u_prev,
        z_t,
        A,
        C,
        alpha,
        u_max,
    )
    return u_k
