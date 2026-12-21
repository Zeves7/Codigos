import unittest
import numpy as np
from DSE.interaction import QinChang


class TestQinChang(unittest.TestCase):
    def setUp(self):
        self.model = QinChang(D=1.0, omega=0.5, mt=0.5,
                              lambda_qcd=0.234, nf=4)

    def test_F_zero_limit(self):
        self.assertAlmostEqual(self.model.F(0.0), 1.0/(4.0*0.5**2))

    def test_interaction_finite_at_zero(self):
        self.assertTrue(np.isfinite(self.model.G_over_k2(0.0)))

    def test_vectorized(self):
        values = self.model.G_over_k2(np.array([0.0, 0.2, 1.0]))
        self.assertEqual(values.shape, (3,))
        self.assertTrue(np.all(np.isfinite(values)))


if __name__ == "__main__":
    unittest.main()
