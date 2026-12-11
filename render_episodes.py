"""Rejouer des modèles sur la validation et les afficher avec le renderer du cours.

Étape 1 — enregistrer les épisodes (aucun run WandB, aucun réentraînement) :
    python render_episodes.py save outputs/ppo-search-ab83f467/models.json --trial lr1e-4

Étape 2 — ouvrir l'interface, puis aller sur http://127.0.0.1:5000 :
    python render_episodes.py serve
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import torch

RENDER_DIR = Path("outputs/render_logs")
ALGORITHMS = {"ppo": "PPO", "sac": "SAC", "ppo-sym": "SymmetricPPO"}


def load_class(algorithm):
    if algorithm == "ppo-sym":
        from ppo_actions import SymmetricPPO  # predict renvoie déjà une position.
        return SymmetricPPO
    import stable_baselines3
    return getattr(stable_baselines3, ALGORITHMS[algorithm])


def save_for_render(env, render_dir):
    """Copie de TradingEnv.save_for_render, sans `inplace=True` refusé par pandas 3.1."""
    import pandas as pd

    base = env.unwrapped
    columns = list(set(base.historical_info.columns) - {f"date_{col}" for col in base._info_columns})
    history = pd.DataFrame(base.historical_info[columns], columns=columns).set_index("date").sort_index()
    render_dir.mkdir(parents=True, exist_ok=True)
    base.df.join(history, how="inner").to_pickle(render_dir / f"{base.name}.pkl")


def save(models_json, trial, split, algorithm, render_dir):
    import trading_common as common

    torch.set_num_threads(1)
    model_class = load_class(algorithm)
    manifest = json.loads(Path(models_json).read_text())
    if trial not in manifest:
        raise SystemExit(f"Configuration inconnue : {trial}. Disponibles : {', '.join(manifest)}")

    from dataclasses import replace

    data = common.prepare_data("data", common.TradingConfig())
    for seed, model_path in manifest[trial].items():
        model = model_class.load(model_path, device="cpu")
        # Rejouer avec le seuil utilisé à l'entraînement de ce modèle.
        settings_path = Path(model_path).parent / "training_config.json"
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        threshold = float(settings.get("rebalance_threshold", data.config.rebalance_threshold))
        config = replace(data.config, rebalance_threshold=threshold)
        tag = "" if threshold == 0.05 else f"-s{round(100 * threshold)}"
        for asset, frame in data.splits[split].items():
            # Même règle d'exécution que l'évaluation : seuil de rééquilibrage inclus.
            name = f"{algorithm}{tag}-{trial}-seed{seed}-{split}-{asset}"
            env = common.create_env(frame, name, config, use_threshold=True)
            obs, info = env.reset(seed=int(seed))
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            save_for_render(env, render_dir)
            env.close()
            print(f"{name} : {info['portfolio_valuation']:.2f}")
    print(f"Épisodes enregistrés dans {render_dir}")


ECHARTS_OLD = "https://assets.pyecharts.org/assets/echarts.min.js"
ECHARTS_NEW = "https://cdn.jsdelivr.net/npm/echarts@6/dist/echarts.min.js"


def serve(render_dir):
    from jinja2 import DictLoader
    from gym_trading_env.renderer import Renderer

    renderer = Renderer(render_logs_dir=str(render_dir))
    # assets.pyecharts.org ne répond plus : charger ECharts depuis jsDelivr,
    # sans modifier la page installée avec la bibliothèque.
    page = (Path(renderer.app.root_path) / "templates" / "index.html").read_text()
    if ECHARTS_OLD not in page:
        raise SystemExit("La page du renderer a changé : vérifier l'adresse d'ECharts.")
    renderer.app.jinja_loader = DictLoader({"index.html": page.replace(ECHARTS_OLD, ECHARTS_NEW)})
    renderer.add_metric("Exposition moyenne", lambda df: f"{100 * df['real_position'].mean():.1f} %")
    renderer.add_metric("Rééquilibrages",
                        lambda df: str(int((df['position'].diff().fillna(0) != 0).sum())))
    renderer.add_line("Moyenne mobile 24 h", lambda df: df["close"].rolling(24).mean(),
                      line_options={"width": 1, "color": "#94A3B8"})
    renderer.run()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    save_parser = sub.add_parser("save", help="Rejouer les modèles et enregistrer les épisodes.")
    save_parser.add_argument("models_json", help="Fichier models.json d'une campagne.")
    save_parser.add_argument("--trial", required=True, help="Configuration à rejouer.")
    save_parser.add_argument("--split", default="validation", choices=["validation"],
                             help="Le test reste réservé à l'évaluation finale.")
    save_parser.add_argument("--algorithm", default="ppo", choices=sorted(ALGORITHMS))
    save_parser.add_argument("--render-dir", type=Path, default=RENDER_DIR)
    serve_parser = sub.add_parser("serve", help="Lancer l'interface du renderer.")
    serve_parser.add_argument("--render-dir", type=Path, default=RENDER_DIR)
    args = parser.parse_args()

    if args.command == "save":
        save(args.models_json, args.trial, args.split, args.algorithm, args.render_dir)
    else:
        serve(args.render_dir)
