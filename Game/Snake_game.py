# Snake_game


import random
import pygame
from game.constants import (
    GRID_WIDTH, GRID_HEIGHT, CELL_SIZE, WINDOW_WIDTH, WINDOW_HEIGHT,
    BLACK, WHITE, GREEN, LIME, RED, GRAY, DARK_GRAY,
    FPS_DEFAULT, FPS_MIN, FPS_MAX,
    UP, DOWN, LEFT, RIGHT,
    REWARD_FOOD, REWARD_DEATH, REWARD_STEP,
)


class SnakeGame:
    def __init__(self, render_mode=True):
        self.render_mode = render_mode
        self.screen = None
        self.clock  = None
        self.font   = None
        self.fps    = FPS_DEFAULT

        self.snake     = []
        self.direction = RIGHT
        self.food      = (0, 0)
        self.score     = 0
        self.done      = False

        self.episode = 0
        self.epsilon = 1.0
        self.paused  = False

        if self.render_mode:
            self._init_pygame()

   
    def _init_pygame(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Snake RL")
        self.clock = pygame.time.Clock()
        self.font  = pygame.font.SysFont("monospace", 16)

   
    def reset(self):
        cx, cy = GRID_WIDTH // 2, GRID_HEIGHT // 2
        self.snake     = [(cx, cy), (cx - 1, cy), (cx - 2, cy)]
        self.direction = RIGHT
        self.score     = 0
        self.done      = False
        self._place_food()
        return self._get_state()

    def _place_food(self):
       
        occupied = set(self.snake)
        empty = [
            (x, y)
            for x in range(GRID_WIDTH)
            for y in range(GRID_HEIGHT)
            if (x, y) not in occupied
        ]
        if empty:
            self.food = random.choice(empty)
        else:
           
            self.food = (-1, -1)

    def step(self, direction):
        if self.done:
            return 0.0, True, self.score

        
        opposites = {UP: DOWN, DOWN: UP, LEFT: RIGHT, RIGHT: LEFT}
        if direction == opposites[self.direction]:
            direction = self.direction   
        self.direction = direction

        hx, hy = self.snake[0]
        dx, dy = self.direction
        new_head = (hx + dx, hy + dy)

        
        if not (0 <= new_head[0] < GRID_WIDTH and 0 <= new_head[1] < GRID_HEIGHT):
            self.done = True
            return REWARD_DEATH, True, self.score

       
        if new_head in self.snake:
            self.done = True
            return REWARD_DEATH, True, self.score

    
        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.score += 1
            self._place_food()
            reward = REWARD_FOOD
        else:
            self.snake.pop()
            reward = REWARD_STEP

        return reward, False, self.score

    def _get_state(self):
        return {
            "snake":     list(self.snake),
            "food":      self.food,
            "direction": self.direction,
            "score":     self.score,
        }

   
    def render(self):
        if not self.render_mode or self.screen is None:
            return
        self.screen.fill(GRAY)
        self._draw_grid()
        self._draw_food()
        self._draw_snake()
        pygame.display.flip()
        self.clock.tick(self.fps)

    def _draw_grid(self):
        for x in range(GRID_WIDTH + 1):
            pygame.draw.line(self.screen, DARK_GRAY,
                             (x * CELL_SIZE, 0),
                             (x * CELL_SIZE, WINDOW_HEIGHT), 1)
        for y in range(GRID_HEIGHT + 1):
            pygame.draw.line(self.screen, DARK_GRAY,
                             (0, y * CELL_SIZE),
                             (WINDOW_WIDTH, y * CELL_SIZE), 1)

    def _draw_snake(self):
        for i, (x, y) in enumerate(self.snake):
            color = LIME if i == 0 else GREEN
            rect  = pygame.Rect(x * CELL_SIZE, y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, color, rect)
            pygame.draw.rect(self.screen, BLACK, rect, 1)

    def _draw_food(self):
        fx, fy = self.food
        rect = pygame.Rect(fx * CELL_SIZE, fy * CELL_SIZE, CELL_SIZE, CELL_SIZE)
        pygame.draw.rect(self.screen, RED, rect)
        pygame.draw.rect(self.screen, BLACK, rect, 1)

   
    def close(self):
        if self.render_mode:
            pygame.quit()