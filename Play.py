# Play


import sys, time
sys.path.insert(0, ".")

from game.environment import SnakeEnvironment
from agent.dqn_agent   import DQNAgent

MODEL_PATH = "model/snake_dqn.weights.h5"


def main():
    env   = SnakeEnvironment(render_mode=True)
    agent = DQNAgent(obs_size=env.OBS_SIZE, action_size=env.ACTION_SIZE)

    try:
        agent.load(MODEL_PATH)
    except Exception as e:
        print(f"  Could not load '{MODEL_PATH}'")
        print(f"  {e}")
        print("  Run train.py first to produce a model.")
        env.close()
        return

    agent.epsilon = 0.0          
    env.epsilon   = 0.0
    env.game.fps  = 8           

    print("=" * 50)
    print("  Playing with trained model")
    print("  P=pause  +/-=speed  Q=quit")
    print("=" * 50)

    episode = 0
    while True:
        obs  = env.reset()
        env.episode = episode
        done = False

        while not done:
            _, quit_flag = env.handle_events()
            if quit_flag:
                env.close()
                print("  Goodbye!")
                return

            if env.paused:
                env.render()
                continue

            action          = agent.choose_action(obs)
            obs, reward, done = env.step(action)
            env.render()

        print(f"  Episode {episode} | Score: {env.score}")
        episode += 1
        time.sleep(0.5)


if __name__ == "__main__":
    main()