# DQN_agent


import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from agent.replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        obs_size:            int   = 10,
        action_size:         int   = 3,
        learning_rate:       float = 0.001,
        gamma:               float = 0.95,
        epsilon_start:       float = 1.0,
        epsilon_min:         float = 0.01,
        epsilon_decay:       float = 0.995,
        replay_capacity:     int   = 50_000,
        batch_size:          int   = 64,
        target_update_freq:  int   = 10,
    ):
        self.obs_size           = obs_size
        self.action_size        = action_size
        self.gamma              = gamma
        self.epsilon            = epsilon_start
        self.epsilon_min        = epsilon_min
        self.epsilon_decay      = epsilon_decay
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq

        self.replay_buffer  = ReplayBuffer(replay_capacity)
        self.policy_network = self._build_network(learning_rate)
        self.target_network = self._build_network(learning_rate)
        self.target_network.set_weights(self.policy_network.get_weights())

    def _build_network(self, lr):
        model = keras.Sequential([
            keras.layers.Dense(128, activation="relu", input_shape=(self.obs_size,)),
            keras.layers.Dense(64,  activation="relu"),
            keras.layers.Dense(self.action_size, activation="linear"),
        ])
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=lr),
            loss="mse"
        )
        return model

    def choose_action(self, state: np.ndarray) -> int:
        if np.random.random() < self.epsilon:
            return np.random.randint(self.action_size)
        q = self.policy_network.predict(state.reshape(1, -1), verbose=0)
        return int(np.argmax(q[0]))

    def remember(self, state, action, reward, next_state, done):
        self.replay_buffer.add(state, action, reward, next_state, done)

    def learn(self):
        if len(self.replay_buffer) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)

        next_q     = self.target_network.predict(next_states, verbose=0)
        max_next_q = np.max(next_q, axis=1)
        targets    = rewards + (1.0 - dones) * self.gamma * max_next_q

        current_q  = self.policy_network.predict(states, verbose=0)
        for i in range(self.batch_size):
            current_q[i, actions[i]] = targets[i]

        self.policy_network.fit(states, current_q, epochs=1, verbose=0)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def update_target_network(self):
        self.target_network.set_weights(self.policy_network.get_weights())

    def save(self, path: str):
        self.policy_network.save_weights(path)
        with open(path + ".eps", "w") as f:
            f.write(str(self.epsilon))
        print(f"  Model saved -> {path}")

    def load(self, path: str):
        self.policy_network.load_weights(path)
        self.target_network.load_weights(path)

        eps_path = path + ".eps"
        if os.path.exists(eps_path):
            with open(eps_path) as f:
                self.epsilon = float(f.read())

        print(f"  Model loaded <- {path} | epsilon={self.epsilon:.4f}")
