"""Rejouer le meilleur SAC et sauvegarder ses épisodes pour le renderer."""

import json
import warnings
from pathlib import Path

import pandas as pd
from stable_baselines3 import SAC
from trading_common import TradingConfig, prepare_data, create_env

SEED = 0
ASSET = "all"  # "all" ou un actif, par exemple "GOLDUSD".
#CAMPAIGN_DIR = Path("outputs/sac-large-20261210")
CAMPAIGN_DIR = Path("outputs/sac-risk-20261211")


def main():
    state = json.loads((CAMPAIGN_DIR / "state.json").read_text())
    best = pd.read_csv(CAMPAIGN_DIR / "confirm/classement.csv").iloc[0]["configuration"]
    model_path = Path(state["stages"]["confirm"][best]["models"][str(SEED)])
    normalization = model_path.parent / "normalization.json"
    config = TradingConfig(**json.loads(normalization.read_text())["config"])
    data = prepare_data("data", config, normalization_path=normalization)
    model = SAC.load(model_path, device="cpu")

    if ASSET != "all" and ASSET not in data.assets:
        raise ValueError(f"Actif inconnu : {ASSET}. Choisir parmi {data.assets}.")
    for asset, frame in data.splits["validation"].items():
        if ASSET not in ("all", asset):
            continue
        name = f"{best}_seed-{SEED}_{asset}_validation"
        env = create_env(frame, name, config, use_threshold=True)
        try:
            obs, _ = env.reset(seed=SEED)
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
            # Le renderer utilise une ancienne option de pandas.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", pd.errors.Pandas4Warning)
                env.get_wrapper_attr("save_for_render")(dir="render_logs")
            print("Épisode sauvegardé :", name)
        finally:
            env.close()


if __name__ == "__main__":
    main()
