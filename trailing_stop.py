"""Décisions espacées et stop suiveur observé aux clôtures."""

from pathlib import Path
import gymnasium as gym
import numpy as np
import pandas as pd


class TradingRules(gym.Wrapper):
    def __init__(self, env, config):
        super().__init__(env)
        self.config = config
        if config.observe_risk:
            self.observation_space = gym.spaces.Box(
                low=np.concatenate([env.observation_space.low, [-np.inf, 0, 0, 0, 0]]).astype(np.float32),
                high=np.concatenate([env.observation_space.high, [np.inf, 1, 1, 1, 1]]).astype(np.float32),
                dtype=np.float32,
            )

    def _state(self, info):
        price = float(self.unwrapped._get_price())
        invested = float(info["real_position"]) > 1e-8
        gain = price / self.entry - 1 if invested and self.entry else 0.0
        drawdown = max(0.0, 1 - price / self.peak) if invested and self.peak else 0.0
        phase = (self.steps % self.config.decision_interval) / max(1, self.config.decision_interval - 1)
        return np.array([gain, drawdown, float(self.armed),
                         self.cooldown / max(1, self.config.stop_cooldown_bars), phase], dtype=np.float32)

    def _observation(self, obs, info):
        return np.concatenate([obs, self._state(info)]).astype(np.float32) if self.config.observe_risk else obs

    def _record(self, info, triggered=False, fill_price=None):
        stop = self.peak * (1 - self.config.trailing_stop_pct) if self.armed and self.peak else None
        details = {"trailing_entry_price": self.entry, "trailing_peak_price": self.peak,
                   "trailing_stop_price": stop, "trailing_active": self.armed,
                   "stop_triggered": triggered, "stop_fill_price": fill_price,
                   "stop_cooldown": self.cooldown}
        info.update(details)
        self.trace.append({"date": info["date"], **details})

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.entry = self.peak = None
        self.armed = False
        self.cooldown = self.steps = 0
        self.trace = []
        self._record(info)
        return self._observation(obs, info), info

    def step(self, action):
        history = self.unwrapped.historical_info
        price = float(self.unwrapped._get_price())
        old_quantity = float(history["portfolio_distribution_asset", -1])
        invested = old_quantity > 1e-8
        if invested:
            self.entry = self.entry or price
            self.peak = max(self.peak or price, price)
            if self.config.trailing_stop_pct > 0 and self.peak >= self.entry * (1 + self.config.trailing_activation_pct):
                self.armed = True
        stop = self.peak * (1 - self.config.trailing_stop_pct) if self.armed else None
        triggered = bool(invested and stop is not None and price <= stop)
        waiting = self.cooldown > 0

        # Une sortie de sécurité contourne le seuil minimal de rééquilibrage.
        if triggered:
            obs, reward, terminated, truncated, info = self.env.env.step(0.0)
        elif waiting or self.steps % self.config.decision_interval != 0 or action is None:
            obs, reward, terminated, truncated, info = self.env.env.step(None)
        else:
            obs, reward, terminated, truncated, info = self.env.step(action)

        quantity = float(info["portfolio_distribution_asset"])
        if quantity <= 1e-8:
            self.entry = self.peak = None
            self.armed = False
        else:
            if old_quantity <= 1e-8:
                self.entry, self.peak, self.armed = price, price, False
            elif quantity > old_quantity + 1e-8:
                self.entry = (old_quantity * self.entry + (quantity - old_quantity) * price) / quantity
            self.peak = max(self.peak, float(self.unwrapped._get_price()))
            if self.config.trailing_stop_pct > 0 and self.peak >= self.entry * (1 + self.config.trailing_activation_pct):
                self.armed = True
        self.cooldown = self.config.stop_cooldown_bars if triggered else max(0, self.cooldown - 1)
        self.steps += 1
        self._record(info, triggered, price if triggered else None)
        return self._observation(obs, info), reward, terminated, truncated, info

    def save_for_render(self, dir="render_logs"):
        self.unwrapped.save_for_render(dir=dir)
        files = list(Path(dir).glob(f"{self.unwrapped.name}_*.pkl"))
        path = max(files, key=lambda p: p.stat().st_mtime_ns)
        frame = pd.read_pickle(path)
        trace = pd.DataFrame(self.trace).set_index("date")
        frame = frame.drop(columns=trace.columns, errors="ignore").join(trace, validate="one_to_one")
        frame.to_pickle(path)
