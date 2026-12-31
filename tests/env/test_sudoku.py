import numpy as np
import pytest

from ragen.env.sudoku.config import SudokuEnvConfig
from ragen.env.sudoku.env import SudokuEnv


@pytest.mark.parametrize("invalid_move", ["malformed", "fixed", "conflict"])
def test_invalid_moves_end_episode_at_step_limit(invalid_move):
    config = SudokuEnvConfig(grid_size=4, max_steps=2)
    env = SudokuEnv(config)
    env.reset(seed=42)
    if invalid_move == "malformed":
        action = "try again"
    elif invalid_move == "fixed":
        row, col = np.argwhere(env.initial_grid != 0)[0]
        action = f"{row + 1},{col + 1},1"
    else:
        for row, col in np.argwhere(env.initial_grid == 0):
            occupied = env.initial_grid[row][env.initial_grid[row] != 0]
            if occupied.size:
                action = f"{row + 1},{col + 1},{occupied[0]}"
                break
        else:
            pytest.fail("The seeded puzzle has no row with both filled and empty cells")

    _, reward, done, info = env.step(action)
    assert reward == config.invalid_action_score
    assert not done
    assert not info["action_is_valid"]

    _, reward, done, info = env.step(action)
    assert reward == config.invalid_action_score
    assert done
    assert not info["success"]

    env.reset(seed=42)
    _, _, done, _ = env.step(action)
    assert not done
