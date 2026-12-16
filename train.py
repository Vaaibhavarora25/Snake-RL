#Train


import os, time
from game.environment import SnakeEnvironment
from agent.dqn_agent   import DQNAgent

NUM_EPISODES = 5000
SAVE_EVERY   = 100
MODEL_PATH   = "model/snake_dqn.weights.h5"
LOG_EVERY    = 10


def main():
    os.makedirs("model", exist_ok=True)

    env   = SnakeEnvironment(render_mode=True)
    agent = DQNAgent(obs_size=env.OBS_SIZE, action_size=env.ACTION_SIZE)

   
    if os.path.exists(MODEL_PATH):
        agent.load(MODEL_PATH)
        print(f"Loaded existing model from {MODEL_PATH}")
    else:
        print("No existing model found. Training from scratch.")

    best_score = 0
    scores     = []

    print("=" * 60)
    print("  Snake RL Training")
    print("  P=pause  +/-=speed  Q=quit")
    print("=" * 60)

    for episode in range(NUM_EPISODES):
        obs  = env.reset()
        env.episode = episode
        env.epsilon = agent.epsilon
        done = False

        while not done:
            _, quit_flag = env.handle_events()
            if quit_flag:
                print("\n  Saving and quitting...")
                agent.save(MODEL_PATH)
                env.close()
                return

            if env.paused:
                env.render()
                continue

            action = agent.choose_action(obs)
            next_obs, reward, done = env.step(action)

            agent.remember(obs, action, reward, next_obs, done)
            agent.learn()
            env.render()
            obs = next_obs

        scores.append(env.score)
        agent.decay_epsilon()
        env.epsilon = agent.epsilon

        if episode % agent.target_update_freq == 0:
            agent.update_target_network()

        if episode % LOG_EVERY == 0:
            recent     = scores[-LOG_EVERY:] if len(scores) >= LOG_EVERY else scores
            avg        = sum(recent) / len(recent)
            best_score = max(best_score, max(scores))
            print(
                f"  Ep {episode:>5d} | Score {env.score:>3d} | "
                f"Avg({LOG_EVERY}) {avg:5.1f} | Best {best_score:>3d} | "
                f"Eps {agent.epsilon:.4f}"
            )

        if episode % SAVE_EVERY == 0 and episode > 0:
            agent.save(MODEL_PATH)

    agent.save(MODEL_PATH)
    print("\n  Done. Final model saved.")
    print(f"  Best score: {best_score}")
    time.sleep(2)
    env.close()


if __name__ == "__main__":
    main()
