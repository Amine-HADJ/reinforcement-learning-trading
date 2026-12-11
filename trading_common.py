"""Données, environnements et évaluation communs aux notebooks du projet."""

from dataclasses import asdict, dataclass, replace
from contextlib import nullcontext
from functools import partial
from pathlib import Path
import json
import hashlib

import gymnasium as gym
import gym_trading_env  # Enregistre les environnements du cours.
import numpy as np
import pandas as pd
from stable_baselines3.common.monitor import Monitor
from trailing_stop import TradingRules

WANDB_ENTITY = "2vzh54v4bm-cpe-lyon-formation-continue"
WANDB_PROJECT = "gold-trading-rl"
SEEDS = (0, 1, 2)
TRIAL_COUNT = 3


@dataclass(frozen=True)
class TradingConfig:
    seed: int = 42
    train_end: str = "2025-04-22 03:00:00"
    validation_end: str = "2025-08-06 19:00:00"
    episode_bars: int = 512
    rebalance_threshold: float = 0.05
    reward_scale: float = 100.0
    portfolio_initial_value: float = 1000.0
    trading_fees: float = 0.1 / 100
    borrow_interest_rate: float = 0.02 / 100 / 24

    decision_interval: int = 1
    trailing_stop_pct: float = 0.0
    trailing_activation_pct: float = 0.03
    stop_cooldown_bars: int = 0
    observe_risk: bool = False

    def __post_init__(self):
        if (not isinstance(self.decision_interval, int) or not isinstance(self.stop_cooldown_bars, int)
                or self.decision_interval < 1 or self.stop_cooldown_bars < 0):
            raise ValueError("Intervalle positif et délai de réentrée non négatif attendus.")
        if not 0 <= self.trailing_stop_pct < 1 or self.trailing_activation_pct < 0:
            raise ValueError("Seuils de stop suiveur invalides.")

    def env_kwargs(self):
        return {
            "portfolio_initial_value": self.portfolio_initial_value,
            "trading_fees": self.trading_fees,
            "borrow_interest_rate": self.borrow_interest_rate,
            "position_range": (0.0, 1.0),
            "initial_position": 0.0,
            "verbose": 0,
        }


@dataclass
class PreparedData:
    splits: dict
    features: list
    mean: pd.Series
    std: pd.Series
    test_end: pd.Timestamp
    config: TradingConfig

    @property
    def assets(self):
        return sorted(self.splits["train"])

    def counts(self):
        return pd.DataFrame({split: {asset: len(frame) for asset, frame in datasets.items()}
                             for split, datasets in self.splits.items()})

    def periods(self):
        rows = []
        for split, frames in self.splits.items():
            for asset, frame in frames.items():
                start, end = frame.index.min(), frame.index.max()
                rows.append({"asset": asset, "split": split, "bars": len(frame),
                             "transitions": len(frame) - 1, "start": str(start), "end": str(end),
                             "calendar_days": (end - start).total_seconds() / 86400})
        return pd.DataFrame(rows)

    def metadata(self):
        return {**asdict(self.config), "assets": self.assets,
                "features": self.features, "test_end": str(self.test_end),
                "asset_weighting": "equal", "periods": self.periods().to_dict("records"),
                "risk_observations": (["entry_return", "drawdown_since_entry_peak", "stop_armed",
                                       "cooldown_fraction", "decision_phase"] if self.config.observe_risk else []),
                "trading_rules_sha256": hashlib.sha256(Path(__file__).with_name("trailing_stop.py").read_bytes()).hexdigest(),
                "shared_module_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def configuration_id(parameters):
    payload = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def trial_configs(base, trials):
    """Exiger trois configurations distinctes, sans modifier la graine par essai."""
    if len(trials) != TRIAL_COUNT:
        raise ValueError(f"Il faut {TRIAL_COUNT} configurations pour chaque algorithme.")
    configs = {}
    for name, changes in trials.items():
        if not isinstance(changes, dict) or "seed" in changes or "seed" in base:
            raise ValueError("Compléter chaque configuration ; la boucle fixe les graines.")
        configs[name] = {**base, **changes}
    if len({configuration_id(config) for config in configs.values()}) != TRIAL_COUNT:
        raise ValueError("Les trois configurations doivent être différentes.")
    return configs


def rank_trials(scores, initial_value=1000.0):
    rows = []
    for trial, frame in scores.items():
        mean, std = frame["agent"].mean(), frame["agent"].std()
        rows.append({"configuration": trial, "mean_portfolio": mean, "std_portfolio": std,
                     "mean_return_pct": 100 * (mean / initial_value - 1),
                     "std_return_pct": 100 * std / initial_value})
    return (pd.DataFrame(rows).set_index("configuration")
            .sort_values(["mean_portfolio", "std_portfolio"], ascending=[False, True]))


def compute_rsi(close, period=14):
    """Calculer le RSI avec amorçage et lissage de Wilder."""
    changes = close.diff()

    averages = pd.DataFrame({
        "gain": changes.clip(lower=0),
        "loss": -changes.clip(upper=0),
    })

    seed = averages.iloc[1:period + 1].mean()
    averages.iloc[:period] = np.nan
    averages.iloc[period] = seed

    averages = averages.ewm(alpha=1 / period, adjust=False).mean()

    total = averages["gain"] + averages["loss"]
    rsi = 100 * averages["gain"] / total

    return rsi.mask(total.eq(0), 50)

def add_features(data):
    """Construire les indicateurs sans utiliser de données futures."""
    result = data.copy()
    close = result["close"]

    if len(result) < 168:
        raise ValueError("Il faut au moins 168 bougies.")

    if (result[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("Les prix doivent être strictement positifs.")

    returns = close.pct_change(fill_method=None)
    result["feature_return_1"] = returns
    result["feature_return_24"] = close.pct_change(
        periods=24, fill_method=None
    )
    result["feature_volatility_24"] = returns.rolling(24).std()

    moving_averages = {
        window: close.rolling(window).mean()
        for window in (24, 72, 168)
    }

    for window, average in moving_averages.items():
        result[f"feature_ma_gap_{window}"] = close / average - 1

    result["feature_ma_cross_24_72"] = (
        moving_averages[24] / moving_averages[72] - 1
    )

    result["feature_rsi_14"] = compute_rsi(close) / 100

    window = 72
    rolling_high = result["high"].rolling(window).max()
    rolling_low = result["low"].rolling(window).min()
    price_range = rolling_high - rolling_low

    high_position = result["high"].rolling(window).apply(
        np.argmax, raw=True
    )
    low_position = result["low"].rolling(window).apply(
        np.argmin, raw=True
    )

    upward = high_position > low_position
    direction = np.where(upward, 1.0, -1.0)

    ratios = np.array([0.236, 0.382, 0.5, 0.618, 0.786])
    gaps = []

    for ratio in ratios:
        level = pd.Series(
            np.where(
                upward,
                rolling_high - ratio * price_range,
                rolling_low + ratio * price_range,
            ),
            index=result.index,
        )
        gaps.append((close - level) / close)

    gap_matrix = np.column_stack(gaps)
    nearest = np.abs(gap_matrix).argmin(axis=1)

    result["feature_fib_direction_72"] = direction
    result["feature_fib_ratio_72"] = ratios[nearest]
    result["feature_fib_gap_72"] = gap_matrix[
        np.arange(len(result)), nearest
    ]

    feature_columns = result.filter(like="feature_").columns

    result[feature_columns] = result[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    return result.dropna(subset=feature_columns)


def prepare_data(data_dir="data", config=None, normalization_path=None):
    """Charger les neuf actifs et ajuster la normalisation sur le train seulement."""
    config = config or TradingConfig()
    files = sorted(Path(data_dir).glob("*.pkl"))
    if len(files) != 9:
        raise ValueError(f"Neuf fichiers attendus, {len(files)} trouvés.")
    market = {}
    for path in files:
        raw = pd.read_pickle(path).sort_index()
        if raw.index.has_duplicates or raw.isna().any().any():
            raise ValueError(f"Données à vérifier : {path.name}")
        asset = path.stem.removeprefix("binance-").removeprefix("yfinance-").removesuffix("-1h")
        market[asset] = add_features(raw)

    features = next(iter(market.values())).filter(like="feature_").columns.tolist()
    if not all(frame.filter(like="feature_").columns.tolist() == features for frame in market.values()):
        raise ValueError("Les colonnes de features diffèrent entre actifs.")
    train_end = pd.Timestamp(config.train_end)
    validation_end = pd.Timestamp(config.validation_end)
    test_end = min(frame.index.max() for frame in market.values())
    if not train_end < validation_end < test_end:
        raise ValueError("Dates de séparation invalides.")
    splits = {"train": {}, "validation": {}, "test": {}}
    for asset, frame in market.items():
        splits["train"][asset] = frame.loc[frame.index < train_end].copy()
        splits["validation"][asset] = frame.loc[(frame.index >= train_end) & (frame.index < validation_end)].copy()
        splits["test"][asset] = frame.loc[(frame.index >= validation_end) & (frame.index <= test_end)].copy()

    if normalization_path is None:
        training = pd.concat([frame[features] for frame in splits["train"].values()])
        mean = training.mean()
        std = training.std(ddof=0).replace(0, 1)
    else:
        saved = json.loads(Path(normalization_path).read_text())
        mean, std = pd.Series(saved["mean"]), pd.Series(saved["std"])
        if list(mean.index) != features or list(std.index) != features:
            raise ValueError("Normalisation incompatible avec les features.")
        if "config" in saved and asdict(TradingConfig(**saved["config"])) != asdict(config):
            raise ValueError("Le protocole diffère de celui du modèle sauvegardé.")

    for split, datasets in splits.items():
        for asset, frame in datasets.items():
            minimum = 2 * config.episode_bars if split == "train" else 2
            if len(frame) < minimum:
                raise ValueError(f"Période trop courte : {asset}, {split}.")
            frame[features] = (frame[features] - mean) / std
            if not np.isfinite(frame[features].to_numpy()).all():
                raise ValueError(f"Features non finies : {asset}, {split}.")
    return PreparedData(splits, features, mean, std, test_end, config)


def save_preprocessing(data, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "normalization.json").write_text(json.dumps({
        "mean": data.mean.to_dict(), "std": data.std.to_dict(),
        "config": asdict(data.config),
    }, indent=2))


def portfolio_reward(history, scale=100.0):
    previous = float(history["portfolio_valuation", -2])
    current = float(history["portfolio_valuation", -1])
    if previous <= 0 or current <= 0:
        raise ValueError("Valeur de portefeuille non positive.")
    return float(scale * np.log(current / previous))


class RebalanceThreshold(gym.ActionWrapper):
    def __init__(self, env, threshold):
        super().__init__(env)
        self.threshold = threshold

    def action(self, action):
        target = float(np.clip(np.asarray(action).item(), 0, 1))
        current = float(self.unwrapped.historical_info["real_position", -1])
        return target if abs(target - current) >= self.threshold else None


def apply_trading_rules(env, config):
    env = RebalanceThreshold(env, config.rebalance_threshold)
    if config.decision_interval > 1 or config.trailing_stop_pct > 0 or config.observe_risk:
        env = TradingRules(env, config)
    return env


def create_env(frame, name, config=None, use_threshold=False):
    config = config or TradingConfig()
    env = gym.make("TradingEnv", df=frame.copy(), name=name,
                   reward_function=partial(portfolio_reward, scale=config.reward_scale),
                   **config.env_kwargs())
    if not use_threshold:
        return env
    return apply_trading_rules(env, config)


def create_training_env(data, train_dir, reward_function=None):
    train_dir = Path(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    if not {path.stem for path in train_dir.glob("*.pkl")} <= set(data.assets):
        raise ValueError("Fichiers inattendus dans le cache d’entraînement.")
    for asset, frame in data.splits["train"].items():
        frame.to_pickle(train_dir / f"{asset}.pkl")
    config = data.config
    # Le fork utilise le générateur NumPy global pour choisir l’actif et le départ.
    np.random.seed(config.seed)
    env = gym.make("MultiDatasetTradingEnv", dataset_dir=str(train_dir / "*.pkl"),
                   max_episode_duration=config.episode_bars,
                   reward_function=reward_function or partial(portfolio_reward, scale=config.reward_scale),
                   **config.env_kwargs())
    return Monitor(apply_trading_rules(env, config))


def evaluate_strategy(model, frame, strategy, config=None, return_metrics=False):
    """Évaluer un modèle ayant predict(), ou une des deux références fixes."""
    config = config or TradingConfig()
    if strategy not in ("cash", "buy_and_hold", "agent"):
        raise ValueError(f"Stratégie inconnue : {strategy}")
    env = create_env(frame, strategy, config, use_threshold=(strategy == "agent"))
    fees, exposures = [], []
    stop_exits = 0
    if return_metrics:
        base, trade = env.unwrapped, env.unwrapped._trade

        def measured_trade(position, price=None):
            execution_price = base._get_price() if price is None else price
            before = base._portfolio.valorisation(execution_price)
            trade(position, price=price)
            fees.append(float(before - base._portfolio.valorisation(execution_price)))

        base._trade = measured_trade  # Frais réellement prélevés, mesurés à prix fixe.
    try:
        obs, info = env.reset(seed=config.seed)
        values = [float(info["portfolio_valuation"])]
        done = False
        step = 0
        while not done:
            if return_metrics:
                exposures.append(float(info["real_position"]))
            if strategy == "cash":
                action = None
            elif strategy == "buy_and_hold":
                action = 1.0 if step == 0 else None
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            values.append(float(info["portfolio_valuation"]))
            stop_exits += int(info.get("stop_triggered", False))
            done = terminated or truncated
            step += 1
        if return_metrics:
            curve = np.asarray(values)
            return values, {
                "agent_stop_exits": stop_exits,
                "agent_fees": sum(fees),
                "agent_trades": int(np.count_nonzero(np.asarray(fees) > 1e-9)),
                "agent_exposure": float(np.mean(exposures)),
                "agent_max_drawdown_pct": float(-100 * np.min(curve / np.maximum.accumulate(curve) - 1)),
            }
        return values
    finally:
        env.close()


def evaluate_all(model, data, split="validation", output_dir=None, run=None, include_metrics=False):
    """Même protocole, mêmes colonnes et mêmes métriques pour tous les algorithmes."""
    if split not in ("validation", "test"):
        raise ValueError("Choisir validation ou test.")
    if run is not None:
        run.define_metric("bar")
        run.define_metric("*", step_metric="bar")
    rows = []
    for asset, frame in data.splits[split].items():
        row = {"asset": asset, "observations": len(frame)}
        for strategy in ("cash", "buy_and_hold", "agent"):
            measured = strategy == "agent" and include_metrics
            evaluated = evaluate_strategy(model, frame, strategy, data.config, return_metrics=measured)
            if measured:
                values, metrics = evaluated
                row.update(metrics)
            else:
                values = evaluated
            row[strategy] = values[-1]
            if run is not None:
                for bar in sorted(set(range(0, len(values), 25)) | {len(values) - 1}):
                    run.log({"bar": bar, f"{asset}/{strategy}": values[bar]})
        rows.append(row)
    results = pd.DataFrame(rows)
    if run is not None:
        import wandb
        run.log({"results": wandb.Table(dataframe=results)})
        for strategy in ("cash", "buy_and_hold", "agent"):
            run.summary[f"mean/{strategy}"] = float(results[strategy].mean())
        for column in results:
            if column.startswith("agent_"):
                run.summary[f"mean/{column}"] = float(results[column].mean())
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / f"results_{split}.csv", index=False)
    return results


def evaluate_seeds(model_class, model_paths, data, split="validation", output_dir=None,
                   algorithm="Agent", group=None, log_to_wandb=False, include_metrics=False):
    """Évaluer chaque modèle puis résumer la variation entre graines."""
    if split not in ("validation", "test"):
        raise ValueError("Choisir validation ou test.")
    if not model_paths:
        raise ValueError("Aucun modèle à évaluer.")
    if log_to_wandb:
        import wandb
    frames = []
    for seed, path in model_paths.items():
        seed, path = int(seed), Path(path)
        run_data = replace(data, config=replace(data.config, seed=seed))
        model = model_class.load(path, device="cpu")
        settings_path = path.parent / "training_config.json"
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        if settings and int(settings["seed"]) != seed:
            raise ValueError("La graine demandée diffère de celle du modèle sauvegardé.")
        trial = settings.get("trial_name", "manual")
        config_id = settings.get("configuration_id", "legacy")
        run_group = group or settings.get("group") or f"{algorithm.lower()}-{trial}-{config_id}"
        context = (wandb.init(
            entity=WANDB_ENTITY, project=WANDB_PROJECT, group=run_group,
            name=f"{algorithm.lower()}-{trial}-{config_id}-{split}-seed-{seed}",
            job_type="evaluation", config={**run_data.metadata(), **settings,
                                          "algorithm": algorithm, "seed": seed,
                                          "training_run_id": path.parent.name, "split": split},
        ) if log_to_wandb else nullcontext(None))
        with context as run:
            frame = evaluate_all(model, run_data, split, path.parent, run, include_metrics=include_metrics)
        frames.append(frame.assign(seed=seed))

    results = pd.concat(frames, ignore_index=True)
    metric_columns = [column for column in results if column.startswith("agent_")]
    seed_scores = results.groupby("seed")[["cash", "buy_and_hold", "agent"] + metric_columns].mean()
    summary = results.groupby("asset", sort=False).agg(
        cash=("cash", "mean"), buy_and_hold=("buy_and_hold", "mean"),
        agent=("agent", "mean"), agent_std=("agent", "std"),
    ).reset_index()
    if metric_columns:
        means = results.groupby("asset", sort=False)[metric_columns].mean().reset_index()
        summary = summary.merge(means, on="asset", validate="one_to_one")
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_dir / f"results_{split}.csv", index=False)
        summary.to_csv(output_dir / f"summary_{split}.csv", index=False)
        seed_scores.to_csv(output_dir / f"seeds_{split}.csv")
    return results, summary, seed_scores


def plot_results(results, algorithm="Agent", initial_value=1000.0, output_path=None):
    import matplotlib.pyplot as plt
    returns = results.set_index("asset")[["buy_and_hold", "agent"]]
    returns = 100 * (returns / initial_value - 1)
    returns = returns.rename(columns={"buy_and_hold": "Buy and Hold", "agent": algorithm})
    ax = returns.plot.barh(figsize=(9, 5), color=["#D97706", "#2563EB"])
    ax.axvline(0, color="gray", linewidth=1)
    ax.set_xlabel("Rendement (%)")
    ax.set_ylabel("")
    ax.set_title(f"{algorithm} — comparaison par actif")
    ax.legend()
    plt.tight_layout()
    if output_path is not None:
        ax.figure.savefig(output_path, dpi=150)
    return ax
