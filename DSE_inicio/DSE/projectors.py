"""Proyectores magnético y eléctrico del gauge de Landau a T finita."""
import numpy as np


def thermal_projectors(k_vec, k4, atol=1e-14):
    """Calcula P^M_mu_nu y P^E_mu_nu en espacio euclídeo 4D.

    Convención: índices espaciales 0,1,2 e índice temporal 3.
    Para |k_vec|=0 pero k4 != 0 se usa el promedio angular
    P^M_ij = (2/3) delta_ij, P^E = P^T-P^M.
    El punto k_mu=0 completo se excluye porque P^T no está definido allí.
    """
    kv = np.asarray(k_vec, dtype=float)
    if kv.shape != (3,):
        raise ValueError("k_vec debe tener tres componentes.")
    ksp2 = float(np.dot(kv, kv))
    k2 = ksp2 + float(k4)**2
    if k2 <= atol:
        raise ValueError("Los proyectores no están definidos en k_mu=0.")

    delta4 = np.eye(4)
    k4vec = np.array([kv[0], kv[1], kv[2], float(k4)])
    PT = delta4 - np.outer(k4vec, k4vec) / k2

    PM = np.zeros((4, 4))
    if ksp2 > atol:
        PM[:3, :3] = np.eye(3) - np.outer(kv, kv) / ksp2
    else:
        PM[:3, :3] = (2.0 / 3.0) * np.eye(3)

    PE = PT - PM
    return PM, PE
