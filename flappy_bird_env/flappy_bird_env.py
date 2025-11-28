from typing import Any, Dict, List, SupportsFloat, Tuple
from gymnasium.core import ActType, ObsType, RenderFrame

import functools

import gymnasium as gym
import numpy as np
import pygame

from gymnasium.spaces import Box, Discrete

from .background import Background
from .base import Base
from .bird import Bird
from .pipe import Pipe


class FlappyBirdEnv(gym.Env):
    action_space = Discrete(2)
    observation_space = Box(low=0, high=255, shape=(800, 576, 3), dtype=np.uint8)
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, render_mode: str | None = None, human_control: bool = False):
        self.render_mode = render_mode
        self.human_control = human_control

        self._background = None
        self._pipes = None
        self._base = None
        self._bird = None

        self._surface = None
        self._clock = None
        if self.render_mode == "human":
            self._clock = pygame.time.Clock()

        self._last_action = 0
        self._score = 0

    @property
    def observation(self) -> ObsType:
        # CORRECTION: Initialise la surface si elle n'existe pas
        if self._surface is None:
            self._initialize_surface()
        
        pixels = pygame.surfarray.pixels3d(self._surface)
        return np.transpose(np.array(pixels), axes=(1, 0, 2))

    def _initialize_surface(self):
        """Initialise pygame et la surface si nécessaire"""
        if self._surface is None:
            pygame.init()
            if self.render_mode == "human":
                pygame.display.init()
                pygame.display.set_caption("Flappy Bird")
                self._surface = pygame.display.set_mode(self._shape)
            else:
                # Mode None ou rgb_array: surface invisible
                self._surface = pygame.Surface(self._shape)

    @property
    def reward(self) -> SupportsFloat:
        reward = 0.0

        # +1 si le bird passe un pipe
        if any([not pipe.passed and pipe.x < self._bird.x for pipe in self._pipes]):
            reward += 1.0

        # petite reward pour survivre
        reward += 0.01

        # reward shaping: rapprocher le bird du centre du gap
        for pipe in self._pipes:
            if pipe.x > self._bird.x:  # premier pipe devant l'oiseau
                gap_center = (pipe.top + pipe.bottom) / 2
                dist = abs(self._bird.y - gap_center)

                shaped = (1 - dist / 400) * 0.1
                reward += shaped
                break

        # pénalité si mort
        if self.terminated:
            reward -= 1.0

        return reward


    @property
    def terminated(self) -> bool:
        return any([*[pipe.collide(self._bird) for pipe in self._pipes],
                    self._bird.y + self._bird.image.get_height() >= 730,
                    self._bird.y < 0])

    @property
    def truncated(self) -> bool:
        return False

    @property
    def info(self) -> Dict[str, Any]:
        return {
            "background": {
                "upper_left": (0, 0)
            },
            "pipes": [{
                "x": pipe.x,
                "height": pipe.height,
                "top": pipe.top,
                "bottom": pipe.bottom,
                "passed": pipe.passed
            } for pipe in self._pipes],
            "base": {
                "x1": self._base.x1,
                "x2": self._base.x2,
                "y": self._base.y
            },
            "bird": {
                "x": self._bird.x,
                "y": self._bird.y,
                "velocity": self._bird.velocity
            },
            "last_action": self._last_action,
            "score": self._score
        }

    def step(self, action: ActType) -> \
            tuple[ObsType, SupportsFloat, bool, bool, Dict[str, Any]]:
        
        if self.human_control:
            keys = pygame.key.get_pressed()
            if keys[pygame.K_SPACE]:
                self._bird.jump()
        else:
            if action == 1:
                self._bird.jump()

        add_pipe = False
        self._bird.move()

        to_be_removed = []
        for pipe in self._pipes:
            if pipe.x + pipe.pipe_top.get_width() < 0:
                to_be_removed.append(pipe)

            if not pipe.passed and pipe.x < self._bird.x:
                self._score += 1
                pipe.passed = True
                add_pipe = True

            pipe.move()

        if add_pipe:
            self._pipes.append(Pipe(700, self.np_random))

        for pipe in to_be_removed:
            self._pipes.remove(pipe)

        self._base.move()

        if self.render_mode == "human":
            self.render()

        return self.observation, self.reward, self.terminated, \
            self.truncated, self.info

    def reset(self, *, seed: int | None = None,
              options: Dict[str, Any] | None = None) \
            -> Tuple[ObsType, Dict[str, Any]]:
        
        super().reset(seed=seed)

        self._background = Background()
        self._pipes = [Pipe(700, self.np_random)]
        self._base = Base(700)
        self._bird = Bird(222, 376)

        # CORRECTION: Ne réinitialise plus la surface à None
        # Elle sera créée si nécessaire par _initialize_surface()
        if self._surface is None:
            self._initialize_surface()

        self._last_action = 0
        self._score = 0

        if self.render_mode is not None:
            self.render()

        return self.observation, self.info

    def render(self) -> RenderFrame | List[RenderFrame] | None:
        if self._surface is None:
            self._initialize_surface()

        assert self._surface is not None, \
            "Something went wrong with pygame. This should never happen."

        self._background.draw(self._surface)
        for pipe in self._pipes:
            pipe.draw(self._surface)
        self._base.draw(self._surface)
        self._bird.draw(self._surface)

        if self.render_mode == "human":
            pygame.event.pump()
            pygame.display.update()
            self._clock.tick(FlappyBirdEnv.metadata["render_fps"])
        elif self.render_mode == "rgb_array":
            return self.observation

    @property
    @functools.cache
    def _width(self) -> int:
        return FlappyBirdEnv.observation_space.shape[1]

    @property
    @functools.cache
    def _height(self) -> int:
        return FlappyBirdEnv.observation_space.shape[0]

    @property
    @functools.cache
    def _shape(self) -> Tuple[int, int]:
        return self._width, self._height

    def close(self) -> None:
        if self._surface is not None:
            if self.render_mode == "human":
                pygame.display.quit()
            pygame.quit()