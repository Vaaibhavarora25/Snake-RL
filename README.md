# Snake-RL

Snake game AI trained using Deep Q-Network (DQN) reinforcement learning from scratch in Python and TensorFlow, without OpenAI Gym or pre-built RL wrappers.

## How It Works

The agent starts with no prior knowledge and explores the grid via epsilon-greedy action selection, storing transitions in a fixed-capacity replay buffer and updating Q-values against a periodically synced target network.

## Project Structure

```text
Snake-RL/
├── game/
│   ├── constants.py        # Grid size, colors, rewards, speed limits
│   ├── snake_game.py       # Game engine and pygame rendering
│   └── environment.py      # RL environment wrapper (8D observation, 3 actions)
├── agent/
│   ├── replay_buffer.py    # Fixed-capacity experience replay buffer
│   └── dqn_agent.py        # Policy and target networks + epsilon checkpointing
├── tests/
│   └── test_core.py        # Unit tests for environment and replay buffer
├── train.py                # Training and checkpoint resume entrypoint
├── play.py                 # Run inference with saved weights
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/Vaaibhavarora25/Snake-RL.git
cd Snake-RL

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training and Checkpoint Resume

```bash
python train.py
```

A Pygame window renders live episodes and logs scores and epsilon every 10 episodes. Weights and current epsilon (`model/snake_dqn.weights.h5` and `.eps`) save periodically every 100 episodes; re-running `python train.py` automatically loads the saved checkpoint and target network weights to resume training.

Expected progression:
- Episodes 0 to 100: mostly random exploration.
- Episodes 100 to 500: consistent wall avoidance and scores between 1 and 5.
- Episodes 500+: active food seeking and self-collision avoidance.

## Playing a Trained Model

```bash
python play.py
```

Controls:
- `P`: Pause / Resume
- `+` or `=`: Increase speed
- `-`: Decrease speed
- `Q`: Quit

## Observation and Action Space

Observation vector (8 floats, relative to current heading):
- `[0, 1]`: Normalized `(food_x - head_x, food_y - head_y)` in `[-1, 1]`
- `[2, 3, 4]`: Wall collision binary flags (ahead, left, right)
- `[5, 6, 7]`: Body collision binary flags (ahead, left, right)

Actions: `0` (turn left), `1` (go straight), `2` (turn right).

## Testing

```bash
pip install pytest
SDL_VIDEODRIVER=dummy pytest tests/test_core.py
```
