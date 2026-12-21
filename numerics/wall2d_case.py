import numpy as np
A = 1.0
s = 2 * np.pi
WALLS = dict(uw0=lambda y: A * np.sin(s * y), Tw0=lambda y: A * np.cos(s * y),
             uw1=lambda y: 0 * y, Tw1=lambda y: A + 0 * y)
