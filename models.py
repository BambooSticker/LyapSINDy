import numpy as np

def van_der_pol_ode(t, x):
    """
    The Van Der Pol model.
    """
    x1, x2 = x
    mu = - 0.5

    dx1 = x2
    dx2 = mu*(1-x1**2)*x2 - x1

    return [dx1, dx2]


def damped_duffing_ode(t, x):
    """The damped Duffing oscillator.

    State: x = [pos, vel] = [x1, x2]
    Dynamics:
        x1_dot = x2
        x2_dot = -delta*x2 - alpha*x1 - beta*x1**3

    Parameters are set to stable defaults: delta>0, alpha>0, beta>=0.
    """
    x1, x2 = x

    # Stable default parameters
    delta = 1.0
    alpha = 1.0
    beta = 1.0

    dx1 = x2
    dx2 = -delta * x2 - alpha * x1 - beta * x1**3

    return [dx1, dx2]


def stable_cubic_cross_coupled_ode(t, x):
    """A stable cubic cross-coupled oscillator.

    State: x = [x, y] = [x1, x2]
    Dynamics:
        x1_dot = -x1 + x2 - x1**3
        x2_dot = -x2 - x1 - x2**3

    The origin is globally asymptotically stable for this system.
    """
    x1, x2 = x

    dx1 = -x1 + x2 - 2*x1**3
    dx2 = -x2 - 3*x1 - 2*x2**3

    return [dx1, dx2]

def damped_pendulum_ode(t, x):
    
    x1, x2 = x
    dx1 = x2
    dx2 = - np.sin(x1) - x2

    return [dx1, dx2]