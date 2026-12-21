
import numpy as np


# ============================================================
# Euclidean Dirac matrices
# ============================================================

def euclidean_gamma_matrices():
    """
    Construct Euclidean gamma matrices satisfying

        {gamma_mu, gamma_nu} = 2 delta_mu_nu I.

    Convention:
        gamma_1, gamma_2, gamma_3: spatial matrices
        gamma_4: temporal matrix

    Returns
    -------
    gamma_spatial : ndarray, shape (3, 4, 4)
    gamma_4       : ndarray, shape (4, 4)
    """

    # Pauli matrices
    sigma_1 = np.array([
        [0, 1],
        [1, 0]
    ], dtype=complex)

    sigma_2 = np.array([
        [0, -1j],
        [1j, 0]
    ], dtype=complex)

    sigma_3 = np.array([
        [1, 0],
        [0, -1]
    ], dtype=complex)

    identity_2 = np.eye(2, dtype=complex)
    zero_2 = np.zeros((2, 2), dtype=complex)

    pauli = [sigma_1, sigma_2, sigma_3]

    gamma_spatial = []

    for sigma in pauli:
        gamma = np.block([
            [zero_2, -1j * sigma],
            [1j * sigma, zero_2]
        ])

        gamma_spatial.append(gamma)

    gamma_spatial = np.array(gamma_spatial)

    gamma_4 = np.block([
        [zero_2, identity_2],
        [identity_2, zero_2]
    ])

    return gamma_spatial, gamma_4


# ============================================================
# Propagator denominator
# ============================================================

def propagator_denominator(p_vec, omega, A, B, C):
    """
    Calculate

        Delta = p^2 A^2 + omega^2 C^2 + B^2.

    Parameters
    ----------
    p_vec : array_like
        Spatial momentum, final dimension must have size 3.

    omega : float or ndarray
        Fermionic Matsubara frequency.

    A, B, C : float or ndarray
        Quark dressing functions.

    Returns
    -------
    ndarray
        Propagator denominator.
    """

    p_vec = np.asarray(p_vec, dtype=float)

    if p_vec.shape[-1] != 3:
        raise ValueError("p_vec must have final dimension equal to 3.")

    px, py, pz = p_vec[..., 0], p_vec[..., 1], p_vec[..., 2]

    px, py, pz, omega, A, B, C = np.broadcast_arrays(
        px, py, pz,
        np.asarray(omega, dtype=float),
        np.asarray(A, dtype=float),
        np.asarray(B, dtype=float),
        np.asarray(C, dtype=float)
    )

    p_squared = px**2 + py**2 + pz**2

    return p_squared * A**2 + omega**2 * C**2 + B**2


# ============================================================
# Inverse quark propagator
# ============================================================

def inverse_propagator(p_vec, omega, A, B, C):
    """
    Construct the inverse Euclidean quark propagator:

        S^{-1} = i gamma_i p_i A + i gamma_4 omega C + B.

    Supports scalar or broadcast-compatible array inputs.

    Returns
    -------
    ndarray
        Matrix with shape (..., 4, 4).
    """

    p_vec = np.asarray(p_vec, dtype=float)

    if p_vec.shape[-1] != 3:
        raise ValueError("p_vec must have final dimension equal to 3.")

    gamma_spatial, gamma_4 = euclidean_gamma_matrices()

    px, py, pz = p_vec[..., 0], p_vec[..., 1], p_vec[..., 2]

    px, py, pz, omega, A, B, C = np.broadcast_arrays(
        px, py, pz,
        np.asarray(omega, dtype=float),
        np.asarray(A, dtype=float),
        np.asarray(B, dtype=float),
        np.asarray(C, dtype=float)
    )

    shape = px.shape

    identity_4 = np.eye(4, dtype=complex)

    result = B[..., None, None] * identity_4

    spatial_term = (
        px[..., None, None] * gamma_spatial[0]
        + py[..., None, None] * gamma_spatial[1]
        + pz[..., None, None] * gamma_spatial[2]
    )

    result = result + 1j * A[..., None, None] * spatial_term

    temporal_term = omega[..., None, None] * gamma_4

    result = result + 1j * C[..., None, None] * temporal_term

    return result.reshape(shape + (4, 4))


# ============================================================
# Quark propagator
# ============================================================

def propagator(p_vec, omega, A, B, C):
    """
    Calculate the Euclidean quark propagator analytically:

        S = (-i gamma_i p_i A - i gamma_4 omega C + B) / Delta.

    No numerical matrix inversion is required.

    Returns
    -------
    ndarray
        Matrix with shape (..., 4, 4).
    """

    p_vec = np.asarray(p_vec, dtype=float)

    if p_vec.shape[-1] != 3:
        raise ValueError("p_vec must have final dimension equal to 3.")

    gamma_spatial, gamma_4 = euclidean_gamma_matrices()

    px, py, pz = p_vec[..., 0], p_vec[..., 1], p_vec[..., 2]

    px, py, pz, omega, A, B, C = np.broadcast_arrays(
        px, py, pz,
        np.asarray(omega, dtype=float),
        np.asarray(A, dtype=float),
        np.asarray(B, dtype=float),
        np.asarray(C, dtype=float)
    )

    delta = propagator_denominator(
        np.stack([px, py, pz], axis=-1),
        omega, A, B, C
    )

    if np.any(delta <= 0):
        raise ValueError("Propagator denominator must be positive.")

    identity_4 = np.eye(4, dtype=complex)

    numerator = B[..., None, None] * identity_4

    spatial_term = (
        px[..., None, None] * gamma_spatial[0]
        + py[..., None, None] * gamma_spatial[1]
        + pz[..., None, None] * gamma_spatial[2]
    )

    numerator = numerator - 1j * A[..., None, None] * spatial_term

    temporal_term = omega[..., None, None] * gamma_4

    numerator = numerator - 1j * C[..., None, None] * temporal_term

    return numerator / delta[..., None, None]
