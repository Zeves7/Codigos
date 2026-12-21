"""Interacción efectiva Qin-Chang en unidades naturales (GeV).

Se implementa G(k^2)/k^2, que es la combinación que aparece
habitualmente en el núcleo efectivo de la ecuación de brecha.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class QinChang:
    """Parámetros de la interacción Qin-Chang.

    Parameters
    ----------
    D : float
        Intensidad infrarroja, en GeV^2.
    omega : float
        Escala de anchura infrarroja, en GeV.
    mt : float
        Escala de regulación UV, en GeV.
    lambda_qcd : float
        Escala Lambda_QCD, en GeV.
    nf : int
        Número de sabores activos usado en gamma_m.
    tau : float
        Parámetro logarítmico; el valor usual es exp(2)-1.
    """
    D: float
    omega: float
    mt: float
    lambda_qcd: float
    nf: int = 4
    tau: float = float(np.e**2 - 1.0)

    def __post_init__(self):
        if self.D <= 0 or self.omega <= 0 or self.mt <= 0:
            raise ValueError("D, omega y mt deben ser positivos.")
        if self.lambda_qcd <= 0:
            raise ValueError("lambda_qcd debe ser positivo.")
        if not isinstance(self.nf, int) or self.nf <= 0:
            raise ValueError("nf debe ser un entero positivo.")
        if self.tau <= 0:
            raise ValueError("tau debe ser positivo.")

    @property
    def gamma_m(self):
        return 12.0 / (33.0 - 2.0 * self.nf)

    def F(self, k2):
        """Función F(k²), con el límite analítico evaluado en k²=0."""
        x = np.asarray(k2, dtype=float)
        if np.any(x < 0):
            raise ValueError("k² euclídeo no puede ser negativo.")
        out = np.empty_like(x)
        small = np.isclose(x, 0.0, atol=1e-14, rtol=0.0)
        out[small] = 1.0 / (4.0 * self.mt**2)
        out[~small] = -np.expm1(-x[~small] / (4.0 * self.mt**2)) / x[~small]
        return float(out) if out.ndim == 0 else out

    def G_over_k2(self, k2):
        """Devuelve G(k²)/k²; esta cantidad es finita en k²=0."""
        x = np.asarray(k2, dtype=float)
        if np.any(x < 0):
            raise ValueError("k² euclídeo no puede ser negativo.")
        infrared = (8.0 * np.pi**2 * self.D / self.omega**4) * np.exp(
            -x / self.omega**2
        )
        argument = self.tau + (1.0 + x / self.lambda_qcd**2)**2
        ultraviolet = (
            8.0 * np.pi**2 * self.gamma_m * self.F(x) / np.log(argument)
        )
        result = infrared + ultraviolet
        return float(result) if result.ndim == 0 else result

    def G(self, k2):
        """Devuelve G(k²) = k² [G(k²)/k²]."""
        x = np.asarray(k2, dtype=float)
        result = x * self.G_over_k2(x)
        return float(result) if result.ndim == 0 else result
