import random

import numpy as np

from ragen.env.sudoku.config import SudokuEnvConfig
from ragen.env.sudoku.env import SudokuEnv


def test_sudoku_reset_preserves_global_rng_state():
    env = SudokuEnv(SudokuEnvConfig(grid_size=4))
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    try:
        first = env.reset(seed=42)
        assert random.getstate() == python_state
        np.testing.assert_equal(np.random.get_state(), numpy_state)

        env.reset(seed=13)
        assert env.reset(seed=42) == first
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
