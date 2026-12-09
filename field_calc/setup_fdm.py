from dataclasses import dataclass
from typing import Callable, Optional
import numpy as np
import numba as nb



@dataclass
class FDMConfig:
    fdm_func: Callable
    stopping_criterion: float
    delta: float
    n_iter: int
    b_min: np.ndarray | None = None
    b_max: np.ndarray | None = None


#@nb.jit(nopython = True)
def solve_fdm(field, boundary, dielectric, config: FDMConfig):

    """
    Perform Finite Difference Method (FDM) iterations until convergence.

    Parameters
    ----------
    field : numpy.ndarray
        Initial potential distribution (0th iteration).
    B : numpy.ndarray
        Boundary condition mask.
    D : numpy.ndarray
        Dielectric constant matrix.
    stopping_criterion : float, optional
        Convergence threshold (default from args.conv).

    Returns
    -------
    field : numpy.ndarray
        Potential distribution after convergence.
    """

  
    converged = np.zeros(field.shape, dtype=np.bool_)
    new_field = field.copy()
    while config.delta > config.stopping_criterion:
        print(f"iteration No = {config.n_iter}, delta = {config.delta}")

        if config.b_min is None or config.b_max is None:
            new_field = config.fdm_func(
                field, new_field,
                boundary, 
                dielectric,
                converged, config.stopping_criterion, config.n_iter)
        else:
            new_field = config.fdm_func(
                field, new_field,
                boundary,
                dielectric,
                config.b_min,
                config.b_max
            )

        config.delta = np.max(np.abs(new_field - field))
        field, new_field = new_field, field
        config.n_iter += 1
    return field


def solve_fdm_SOR(field, boundary, config, omega=1.1):
    residual_history = []
    config.delta = np.inf
    residual_max = np.inf
    
    while config.delta > config.stopping_criterion:
        print(f"iteration No = {config.n_iter}, delta = {config.delta}, residue = {residual_max}")
        field, config.delta, residual_max = config.fdm_func(
            field,
            boundary,
            omega
        )

        config.n_iter += 1


        residual_history.append(residual_max)
        """
        if config.n_iter % 100 == 0:
            print(
                f"Iteration = {config.n_iter}, "
                f"delta = {config.delta:.3e}"
            )
        """
    
    import matplotlib.pyplot as plt

    plt.semilogy(residual_history)
    plt.xlabel("Iteration")
    plt.ylabel("Maximum residual")
    plt.grid()
    plt.show()
    return field

@nb.njit
def calculate_residual(F, B):

    residual_max = 0.0
    residual_mean = 0.0
    n_cells = 0

    max_i = -1
    max_j = -1

    for i in range(1, F.shape[0] - 1):
        for j in range(1, F.shape[1] - 1):

            if B[i, j] != 3:
                continue

            R = (
                F[i+1, j] +
                F[i-1, j] +
                F[i, j+1] +
                F[i, j-1] -
                4.0 * F[i, j]
            )

            r = abs(R)

            if r > residual_max:
                residual_max = r
                max_i = i
                max_j = j

            residual_mean += r
            n_cells += 1

    if n_cells > 0:
        residual_mean /= n_cells

    return residual_max, residual_mean, max_i, max_j

@nb.njit
def residual_map(F, B):

    R = np.zeros_like(F)

    for i in range(1, F.shape[0]-1):
        for j in range(1, F.shape[1]-1):

            if B[i,j] == 3:

                R[i,j] = (
                    F[i+1,j] + F[i-1,j] +
                    F[i,j+1] + F[i,j-1] -
                    4*F[i,j]
                )

    return R

@nb.njit
def fdm_weighting_2D_SOR_2(F, B, omega):

    delta_max = 0.0

    for i in range(1, F.shape[0] - 1):
        for j in range(1, F.shape[1] - 1):

            if B[i, j] == 3:

                old_value = F[i, j]

                v_gs = (
                    F[i+1, j] +
                    F[i-1, j] +
                    F[i, j+1] +
                    F[i, j-1]
                ) / 4.0

                new_value = old_value + omega * (
                    v_gs - old_value
                )

                F[i, j] = new_value

                delta = abs(new_value - old_value)

                if delta > delta_max:
                    delta_max = delta

    return F, delta_max


def solve_fdm_SOR(field, boundary, config, omega=1.1):

    residual_max = np.inf
    residual_max_history = []
    residual_mean_history = []
    max_i_history = []
    max_j_history = []
    while residual_max > config.stopping_criterion:

        field, config.delta = fdm_weighting_2D_SOR_2(
            field,
            boundary,
            omega
        )

        residual_max, residual_mean, max_i, max_j = calculate_residual(
            field,
            boundary
        )

        config.n_iter += 1

        if config.n_iter % 100 == 0:
            print(
                f"Iteration: {config.n_iter}, "
                f"Delta: {config.delta:.3e}, "
                f"Residual: {residual_max:.3e}"
            )

        residual_max_history.append(residual_max)
        residual_mean_history.append(residual_mean)
        max_i_history.append(max_i)
        max_j_history.append(max_j)
    import matplotlib.pyplot as plt

    R = residual_map(field, boundary)

    plt.figure(figsize=(10, 7))
    plt.imshow(R, origin="lower", cmap="RdBu_r")
    plt.colorbar(label="Laplace residual")
    plt.title("Spatial distribution of residual")
    plt.show()


    plt.semilogy(residual_max_history, label="Residual max")
    plt.semilogy(residual_mean_history, label="Residual mean")

    plt.xlabel("Iteration")
    plt.ylabel("Residual")
    plt.legend()
    plt.grid()
    plt.show()

    plt.plot(max_i_history, label="Position indice i residue max")
    plt.plot(max_j_history, label="Position indice  j residue max")

    plt.xlabel("Iteration")
    plt.ylabel("Residual")
    plt.legend()
    plt.grid()
    plt.show()
    return field

