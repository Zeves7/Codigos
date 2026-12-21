
import unittest
import numpy as np

from DSE.propagator import (
    euclidean_gamma_matrices,
    inverse_propagator,
    propagator,
    propagator_denominator
)


class TestPropagator(unittest.TestCase):

    def test_gamma_algebra(self):
        gamma_spatial, gamma_4 = euclidean_gamma_matrices()

        gamma = list(gamma_spatial) + [gamma_4]

        identity = np.eye(4, dtype=complex)

        for mu in range(4):
            for nu in range(4):

                anticommutator = (
                    gamma[mu] @ gamma[nu]
                    + gamma[nu] @ gamma[mu]
                )

                expected = 2 * identity if mu == nu else np.zeros((4, 4))

                np.testing.assert_allclose(
                    anticommutator,
                    expected,
                    atol=1e-12
                )

    def test_propagator_inverse(self):
        p_vec = np.array([0.3, 0.2, 0.1])
        omega = 0.5

        A = 1.2
        B = 0.4
        C = 1.1

        S_inv = inverse_propagator(p_vec, omega, A, B, C)
        S = propagator(p_vec, omega, A, B, C)

        result = S_inv @ S

        np.testing.assert_allclose(
            result,
            np.eye(4),
            atol=1e-12
        )

    def test_zero_spatial_momentum(self):
        p_vec = np.zeros(3)

        delta = propagator_denominator(
            p_vec,
            omega=0.5,
            A=1.0,
            B=0.3,
            C=1.0
        )

        expected = 0.5**2 + 0.3**2

        np.testing.assert_allclose(delta, expected, rtol=1e-10, atol=1e-12)

    def test_vectorized_propagator(self):
        p_vec = np.array([
            [0.1, 0.0, 0.0],
            [0.2, 0.1, 0.0],
            [0.3, 0.2, 0.1]
        ])

        omega = np.array([0.5, 1.5, 2.5])

        A = np.ones(3)
        B = np.full(3, 0.3)
        C = np.ones(3)

        S = propagator(p_vec, omega, A, B, C)

        self.assertEqual(S.shape, (3, 4, 4))

        S_inv = inverse_propagator(p_vec, omega, A, B, C)

        identity = S_inv @ S

        for matrix in identity:
            np.testing.assert_allclose(
                matrix,
                np.eye(4),
                atol=1e-12
            )


if __name__ == "__main__":
    unittest.main()
