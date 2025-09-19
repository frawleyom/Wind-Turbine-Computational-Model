from beam_parameters import *

import numpy as np
import scipy.special

def chebyshev_t(n, l, x):
    """Calculates the shifted Chebyshev polynomial of the first kind."""
    x_shifted = (2 / l) * x - 1  # Shifted from [-1 1] to [0 l]
    if n == 0:
        return 1.0
    elif n == 1:
        return x_shifted
    else:
        cheb = np.zeros(n + 1)
        cheb[0] = 1.0
        cheb[1] = x_shifted
        for i in range(1, n):
            cheb[i + 1] = 2 * x_shifted * cheb[i] - cheb[i - 1]
        return cheb[n]

def gegenbauer_c(n, alpha, l, x):
    """Calculates the shifted Gegenbauer polynomial."""
    x_shifted = (2 / l) * x - 1  # Shifted from [-1 1] to [0 l]
    if n == 0:
        return 1.0
    elif n == 1:
        return 2 * alpha * x_shifted
    elif n >= 2:
        gegen = np.zeros(n + 1)
        gegen[0] = 1.0
        gegen[1] = 2 * alpha * x_shifted
        for i in range(1, n):
            gegen[i + 1] = (1 / (i + 1)) * (2 * x_shifted * (i + alpha) * gegen[i] - (i + 2 * alpha -1) * gegen[i - 1])
        return gegen[n]
    else:
        return 0.0

def chebyshev_diff(n, m, l, x):
    """Calculates the derivative of shifted Chebyshev polynomials."""
    if m > n:
        return 0.0
    else:
        return 2**m * n * scipy.special.gamma(m) * gegenbauer_c(n - m, m, l, x)

def cheb_series(n, m, l, x, a):
    """Evaluates a Chebyshev series and its derivatives."""
    y = 0.0
    for i in range(n + 1):
        if m == 0:
            y += a[i] * chebyshev_t(i, l, x)
        else:
            y += a[i] * chebyshev_diff(i, m, l, x)
    return y



