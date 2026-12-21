import unittest
import numpy as np

from DSE.interaction import QinChang
from DSE.self_energy import SelfEnergyIntegrator


class TestSelfEnergyIntegrator(unittest.TestCase):
    def setUp(self):
        self.interaction = QinChang(
            D=1.0, omega=0.5, mt=0.5, lambda_qcd=0.234, nf=4
        )
        self.integrator = SelfEnergyIntegrator(
            interaction=self.interaction,
            temperature=0.15,
            q_max=2.0,
            n_q=8,
            n_angle=8,
        )

    def test_quadrature_domains_and_weights(self):
        q, wq = self.integrator.q_nodes_weights
        x, wx = self.integrator.angle_nodes_weights

        self.assertTrue(np.all(q > 0.0))
        self.assertTrue(np.all(q < self.integrator.q_max))
        self.assertTrue(np.all(wq > 0.0))
        self.assertTrue(np.all(x > -1.0))
        self.assertTrue(np.all(x < 1.0))
        self.assertAlmostEqual(float(np.sum(wq)), 2.0, places=12)
        self.assertAlmostEqual(float(np.sum(wx)), 2.0, places=12)

    def test_output_is_finite_4_by_4_matrix(self):
        q, _ = self.integrator.q_nodes_weights
        omega_m = np.array([-3*np.pi*0.15, -np.pi*0.15,
                           np.pi*0.15, 3*np.pi*0.15])
        shape = (omega_m.size, q.size)
        A = np.ones(shape)
        B = np.full(shape, 0.3)
        C = np.ones(shape)

        sigma = self.integrator.evaluate(
            p=0.4,
            omega_n=np.pi*0.15,
            omega_m=omega_m,
            A=A,
            B=B,
            C=C,
        )

        self.assertEqual(sigma.shape, (4, 4))
        self.assertTrue(np.all(np.isfinite(sigma)))

    def test_rejects_wrong_dressing_shape(self):
        q, _ = self.integrator.q_nodes_weights
        omega_m = np.array([-np.pi*0.15, np.pi*0.15])
        wrong = np.ones((2, q.size + 1))

        with self.assertRaises(ValueError):
            self.integrator.evaluate(
                p=0.2,
                omega_n=np.pi*0.15,
                omega_m=omega_m,
                A=wrong,
                B=wrong,
                C=wrong,
            )


if __name__ == "__main__":
    unittest.main()
