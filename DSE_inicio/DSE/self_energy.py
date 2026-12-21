"""Autoenergía matricial en la aproximación rainbow a T finita.

Convenciones:
- Espacio euclídeo; índices espaciales 0,1,2 y temporal 3.
- S^{-1}(p_n) = i gamma_i p_i A + i gamma_4 omega_n C + B.
- K_{mu nu}(k) = [G(k^2)/k^2] [P^M_{mu nu}(k) + P^E_{mu nu}(k)].
- La integral azimutal se realiza analíticamente usando simetría rotacional.

La función evaluate calcula Sigma para un momento externo espacial p=|p| y
una frecuencia externa omega_n. A, B y C deben estar tabuladas como
arreglos de forma (N_omega, N_q), evaluados en las frecuencias internas
omega_m y los nodos radiales q de esta clase.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray

from .propagator import euclidean_gamma_matrices, propagator
from .projectors import thermal_projectors


@dataclass(frozen=True)
class SelfEnergyIntegrator:
    """Cuadratura de Gauss-Legendre para la autoenergía a temperatura finita.

    Parameters
    ----------
    interaction:
        Objeto QinChang (o compatible) que implemente G_over_k2(k2).
    temperature:
        Temperatura en GeV.
    q_max:
        Corte superior radial en GeV.
    n_q:
        Número de nodos radiales de Gauss-Legendre.
    n_angle:
        Número de nodos para x=cos(theta).
    color_factor:
        Factor de color C_F; 4/3 para SU(3).
    """
    interaction: object
    temperature: float
    q_max: float
    n_q: int = 32
    n_angle: int = 24
    color_factor: float = 4.0 / 3.0

    def __post_init__(self) -> None:
        if self.temperature <= 0.0:
            raise ValueError("temperature debe ser positiva.")
        if self.q_max <= 0.0:
            raise ValueError("q_max debe ser positivo.")
        if self.n_q < 2 or self.n_angle < 2:
            raise ValueError("n_q y n_angle deben ser al menos 2.")
        if self.color_factor <= 0.0:
            raise ValueError("color_factor debe ser positivo.")
        if not callable(getattr(self.interaction, "G_over_k2", None)):
            raise TypeError("interaction debe implementar G_over_k2(k2).")

    @property
    def q_nodes_weights(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Nodos y pesos radiales en [0,q_max]."""
        x, w = np.polynomial.legendre.leggauss(self.n_q)
        q = 0.5 * self.q_max * (x + 1.0)
        weights = 0.5 * self.q_max * w
        return q, weights

    @property
    def angle_nodes_weights(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Nodos y pesos para cos(theta) en [-1,1]."""
        return np.polynomial.legendre.leggauss(self.n_angle)

    def evaluate(
        self,
        p: float,
        omega_n: float,
        omega_m: NDArray[np.float64],
        A: NDArray[np.float64],
        B: NDArray[np.float64],
        C: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Calcula la matriz 4x4 Sigma(p, omega_n).

        A, B, C tienen forma (N_matsubara, n_q), con la segunda dimensión
        correspondiente exactamente a los nodos q de ``q_nodes_weights``.
        ``omega_m`` contiene las frecuencias fermiónicas internas.

        Devuelve una matriz compleja de forma (4,4).
        """
        if p < 0.0:
            raise ValueError("p debe ser no negativo.")

        omega_m = np.asarray(omega_m, dtype=float)
        A = np.asarray(A, dtype=float)
        B = np.asarray(B, dtype=float)
        C = np.asarray(C, dtype=float)

        expected_shape = (omega_m.size, self.n_q)
        if omega_m.ndim != 1 or omega_m.size == 0:
            raise ValueError("omega_m debe ser un arreglo 1D no vacío.")
        for name, values in (("A", A), ("B", B), ("C", C)):
            if values.shape != expected_shape:
                raise ValueError(
                    f"{name} debe tener forma {expected_shape}; "
                    f"se recibió {values.shape}."
                )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contiene valores no finitos.")

        q_nodes, q_weights = self.q_nodes_weights
        x_nodes, x_weights = self.angle_nodes_weights

        gamma_spatial, gamma_4 = euclidean_gamma_matrices()
        gamma = np.concatenate((gamma_spatial, gamma_4[None, :, :]), axis=0)

        p_vec = np.array([0.0, 0.0, float(p)])
        sigma = np.zeros((4, 4), dtype=np.complex128)

        # d^3q/(2 pi)^3 = q^2 dq d(cos(theta))/(4 pi^2)
        # tras integrar analíticamente el ángulo azimutal.
        measure_prefactor = (
            self.color_factor * self.temperature / (4.0 * np.pi**2)
        )

        for im, omega in enumerate(omega_m):
            for iq, q in enumerate(q_nodes):
                a_val = A[im, iq]
                b_val = B[im, iq]
                c_val = C[im, iq]

                for x, wx in zip(x_nodes, x_weights):
                    sin_theta = np.sqrt(max(0.0, 1.0 - x*x))
                    q_vec = np.array([q*sin_theta, 0.0, q*x])
                    k_vec = p_vec - q_vec
                    k4 = float(omega_n - omega)
                    k2 = float(np.dot(k_vec, k_vec) + k4*k4)

                    # Los nodos de Gauss no incluyen los extremos angulares;
                    # q tampoco incluye cero. Por tanto k=0 no se muestrea
                    # exactamente en esta cuadratura.
                    if k2 <= 0.0:
                        raise FloatingPointError(
                            "Se encontró k^2=0; revise la cuadratura."
                        )

                    pm, pe = thermal_projectors(k_vec, k4)
                    kernel_tensor = pm + pe
                    kernel_scalar = float(self.interaction.G_over_k2(k2))

                    s_internal = propagator(
                        q_vec, omega, a_val, b_val, c_val
                    )

                    contraction = np.zeros((4, 4), dtype=np.complex128)
                    for mu in range(4):
                        for nu in range(4):
                            coefficient = kernel_tensor[mu, nu]
                            if coefficient != 0.0:
                                contraction += (
                                    coefficient
                                    * gamma[mu]
                                    @ s_internal
                                    @ gamma[nu]
                                )

                    weight = (
                        measure_prefactor
                        * q*q
                        * q_weights[iq]
                        * wx
                    )
                    sigma += weight * kernel_scalar * contraction

        return sigma
