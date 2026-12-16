import numpy as np

from agent.replay_buffer import ReplayBuffer
from game.constants import GRID_HEIGHT, GRID_WIDTH, REWARD_DEATH
from game.environment import SnakeEnvironment


def test_reset_returns_expected_observation_shape_and_bounds():
    env = SnakeEnvironment(render_mode=False)
    obs = env.reset()

    assert isinstance(obs, np.ndarray)
    assert obs.shape == (env.OBS_SIZE,)
    assert obs.dtype == np.float32
    assert -1.0 <= obs[0] <= 1.0
    assert -1.0 <= obs[1] <= 1.0
    assert set(obs[2:].tolist()).issubset({0.0, 1.0})


def test_step_accepts_all_valid_actions_and_resets_cleanly():
    env = SnakeEnvironment(render_mode=False)
    for action in (0, 1, 2):
        env.reset()
        obs, reward, done = env.step(action)
        assert obs.shape == (env.OBS_SIZE,)
        assert isinstance(reward, float)
        assert isinstance(done, bool)

    env.reset()
    done = False
    last_reward = 0.0
    for _ in range(max(GRID_WIDTH, GRID_HEIGHT) + 2):
        _, last_reward, done = env.step(1)
        if done:
            break

    assert done is True
    assert last_reward == REWARD_DEATH

    fresh = env.reset()
    assert fresh.shape == (8,)
    assert env.score == 0
    assert env.game.done is False
    assert len(env.game.snake) == 3


def test_replay_buffer_eviction_and_batch_shapes():
    buf = ReplayBuffer(capacity=4)
    for i in range(6):
        s = np.full((8,), float(i), dtype=np.float32)
        ns = np.full((8,), float(i + 1), dtype=np.float32)
        buf.add(s, i % 3, float(i), ns, i == 5)

    assert len(buf) == 4
    assert buf.buffer[0][0][0] == 2.0

    states, actions, rewards, next_states, dones = buf.sample(batch_size=3)
    assert states.shape == (3, 8)
    assert actions.shape == (3,)
    assert rewards.shape == (3,)
    assert next_states.shape == (3, 8)
    assert dones.shape == (3,)
    assert states.dtype == np.float32
    assert actions.dtype == np.int32
