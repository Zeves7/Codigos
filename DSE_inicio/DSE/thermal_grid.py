"""Discretización espacial y frecuencias de Matsubara."""
from dataclasses import dataclass
import numpy as np


@dataclass
class ThermalGrid:
    """Malla radial espacial y malla fermiónica de Matsubara.

    La malla radial usa puntos uniformes en p. En una versión posterior
    podremos añadir cuadraturas de Gauss-Legendre o mallas logarítmicas.
    """
    temperature: float
    p_max: float
    n_p: int
    n_matsubara: int

    def __post_init__(self):
        if self.temperature <= 0:
            raise ValueError("Esta malla térmica requiere T > 0.")
        if self.p_max <= 0:
            raise ValueError("p_max debe ser positivo.")
        if self.n_p < 2:
            raise ValueError("n_p debe ser al menos 2.")
        if self.n_matsubara < 1:
            raise ValueError("n_matsubara debe ser al menos 1.")

    @property
    def p(self):
        """Puntos de momento espacial, desde 0 hasta p_max."""
        return np.linspace(0.0, self.p_max, self.n_p)

    @property
    def omega_fermion(self):
        """Frecuencias ±πT, ±3πT, ... en orden creciente."""
        n = np.arange(-self.n_matsubara, self.n_matsubara)
        return (2 * n + 1) * np.pi * self.temperature

    @property
    def omega_boson(self):
        """Frecuencias bosónicas correspondientes a diferencias n-m."""
        ell = np.arange(-(2 * self.n_matsubara - 1),
                        2 * self.n_matsubara)
        return 2 * ell * np.pi * self.temperature

    def k2(self, p, q, cos_theta, omega_n, omega_m):
        """k² = |p-q|² + (ω_n-ω_m)² para magnitudes p,q."""
        return p*p + q*q - 2.0*p*q*cos_theta + (omega_n-omega_m)**2
