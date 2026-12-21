import unittest
import numpy as np
from DSE.thermal_grid import ThermalGrid


class TestThermalGrid(unittest.TestCase):
    def test_lowest_fermion_frequency(self):
        grid = ThermalGrid(temperature=0.15, p_max=5.0,
                           n_p=101, n_matsubara=4)
        self.assertAlmostEqual(grid.omega_fermion[3], -np.pi*0.15)
        self.assertAlmostEqual(grid.omega_fermion[4], np.pi*0.15)

    def test_momentum_transfer_nonnegative(self):
        grid = ThermalGrid(0.15, 5.0, 10, 3)
        value = grid.k2(0.4, 0.7, 0.2, np.pi*0.15, -np.pi*0.15)
        self.assertGreaterEqual(value, 0.0)


if __name__ == "__main__":
    unittest.main()
