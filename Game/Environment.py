# Environment


import numpy as np
from game.constants import UP, DOWN, LEFT, RIGHT, GRID_WIDTH, GRID_HEIGHT
from game.snake_game import SnakeGame

_TURN_LEFT  = {UP: LEFT,  LEFT: DOWN,  DOWN: RIGHT, RIGHT: UP}
_TURN_RIGHT = {UP: RIGHT, RIGHT: DOWN, DOWN: LEFT,  LEFT: UP}


class SnakeEnvironment:
    ACTION_SIZE = 3
    OBS_SIZE    = 10

    def __init__(self, render_mode=True):
        self.game = SnakeGame(render_mode=render_mode)

   
    def reset(self):
        self.game.reset()
        return self._get_observation()

    def step(self, action):
        direction        = self._action_to_direction(action)
        reward, done, _  = self.game.step(direction)
        obs              = self._get_observation()
        return obs, reward, done

   
    def _action_to_direction(self, action):
        cur = self.game.direction
        if   action == 0: return _TURN_LEFT[cur]
        elif action == 2: return _TURN_RIGHT[cur]
        else:             return cur

   
    def _get_observation(self):
        snake     = self.game.snake
        head      = snake[0]
        food      = self.game.food
        direction = self.game.direction

        
        food_rel_x = (food[0] - head[0]) / GRID_WIDTH
        food_rel_y = (food[1] - head[1]) / GRID_HEIGHT

     
        ahead      = _offset(head, direction)
        left_cell  = _offset(head, _TURN_LEFT[direction])
        right_cell = _offset(head, _TURN_RIGHT[direction])


        wall_ahead  = float(_is_wall(ahead))
        wall_left   = float(_is_wall(left_cell))
        wall_right  = float(_is_wall(right_cell))

        body_set   = set(snake[1:])
        body_ahead = float(ahead      in body_set)
        body_left  = float(left_cell  in body_set)
        body_right = float(right_cell in body_set)

       
        dir_x, dir_y = direction

        obs = np.array([
            food_rel_x, food_rel_y,
            wall_ahead, wall_left, wall_right,
            body_ahead, body_left, body_right,
            float(dir_x), float(dir_y),       
        ], dtype=np.float32)

        return obs



    @property
    def score(self):       return self.game.score

    @property
    def episode(self):     return self.game.episode
    @episode.setter
    def episode(self, v):  self.game.episode = v

    @property
    def epsilon(self):     return self.game.epsilon
    @epsilon.setter
    def epsilon(self, v):  self.game.epsilon = v

    def render(self):      self.game.render()
    def handle_events(self): return self.game.handle_events()

    @property
    def paused(self):      return self.game.paused

    def close(self):       self.game.close()




def _offset(pos, direction):
    return (pos[0] + direction[0], pos[1] + direction[1])

def _is_wall(pos):
    return not (0 <= pos[0] < GRID_WIDTH and 0 <= pos[1] < GRID_HEIGHT)