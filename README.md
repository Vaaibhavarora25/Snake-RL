# Snake-RL

Snake game AI using reinforcement learning (DQN)
A Snake game where the AI learns to play using Deep Q-Network (DQN) reinforcement learning. Built from scratch — no OpenAI Gym, no pre-built environments.

## How it works

The snake starts knowing nothing. It plays thousands of games, dying over and over, and gradually learns which moves lead to food and which lead to walls. The brain is a small neural network that improves with every episode.


## Project structure

Snake-Rl/
├── game/
│   ├── constants.py        # Grid size, colours, rewards, speed limits
│   ├── snake_game.py       # game engine + pygame rendering
│   └── environment.py      # RL wrapper — observations and actions
├── agent/
│   ├── replay_buffer.py    # Experience replay memory
│   └── dqn_agent.py        # Neural network + learning logic
├── train.py                # Training script
├── play.py                 # play with a trained model
└── requirements.txt

## Setup
```bash
git clone <your-repo-url>
cd Snake-RL

python -m venv venv
source venv/bin/activate         

pip install -r requirements.txt
```

## Training
```bash
python train.py
```

A live Pygame window opens while the snake learns. The terminal prints stats every 10 episodes. Model weights save to `model/` every 100 episodes.

**What to expect:**

- First ~100 episodes: mostly random, dies fast. Normal.
- 100–500: scores of 1–5 start appearing. It is learning to avoid walls.
- 500+: scores climb. It starts chasing food and dodging its own body.
- Full training takes roughly 10–30 minutes on a CPU.

## Playing a trained model
```bash
python play.py
```

Loads the saved model and watches it play. No learning happens.

## Controls

| Key     | Action          |
|---------|-----------------|
| P       | Pause / Resume  |
| + or =  | Speed up        |
| -       | Slow down       |
| Q       | Quit            |

## Observation space

The agent sees 8 numbers:

| Index   | Meaning |
|---------|---------|
| 0, 1    | Food position relative to head (x, y), normalised to [-1, 1]  |
| 2, 3, 4 | Wall directly ahead / to the left / to the right (0 or 1)     |
| 5, 6, 7 | Own body directly ahead / to the left / to the right (0 or 1) |

All directional signals are relative to the snake's current heading, which matches the relative action space.

## Action space

| Action | Meaning |
|--------|---------|
| 0      | Turn left (relative to current heading)  |
| 1      | Go straight                              |
| 2      | Turn right (relative to current heading) |

## Tuning

- game settings live in `game/constants.py` (grid size, rewards, speed).
- agent hyperparameters are the constructor arguments in `agent/dqn_agent.py` (learning rate, gamma, epsilon decay, network layer sizes, replay buffer capacity).
- Training length is `NUM_EPISODES` in `train.py`.

## Dependencies

| Package    | Used for                     |
|------------|------------------------------|
| pygame     | Rendering and keyboard input |
| numpy      | Array operations             |
| tensorflow | Neural network (DQN)         |