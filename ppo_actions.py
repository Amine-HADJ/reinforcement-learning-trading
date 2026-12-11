"""PPO avec des actions entre -1 et 1, converties en positions entre 0 et 1.

La politique de PPO tire ses actions dans une loi normale centrée au départ sur 0.
Avec l'espace d'actions [0, 1] de l'environnement, ce centre est sur le bord
« tout en cash » et les tirages négatifs sont coupés à 0 : la politique peut se
bloquer en cash. Avec [-1, 1], le centre de départ correspond à la position 0,5.

- Entraînement : `SymmetricAction` enveloppe l'environnement.
- Évaluation : `SymmetricPPO.predict` applique la même conversion, car
  `trading_common.evaluate_strategy` crée un environnement sans ce wrapper.
"""

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO

ACTION_MAPPING = "position = (action + 1) / 2, action dans [-1, 1]"


def to_position(action):
    """Convertir une action de [-1, 1] en position de [0, 1]."""
    return (np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0) + 1.0) / 2.0


class SymmetricAction(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        space = env.action_space
        if not (isinstance(space, gym.spaces.Box) and np.allclose(space.low, 0) and np.allclose(space.high, 1)):
            raise ValueError(f"Espace d'actions [0, 1] attendu, reçu : {space}")
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=space.shape, dtype=np.float32)

    def action(self, action):
        return to_position(action)


class SymmetricPPO(PPO):
    """PPO entraîné sur SymmetricAction ; predict renvoie directement une position."""

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        action, state = super().predict(observation, state, episode_start, deterministic)
        return to_position(action), state
