"""Campagne SAC exploratoire, reprenable et limitée à la validation."""

from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from time import monotonic
from uuid import uuid4
import hashlib
import json

import pandas as pd
import torch
import wandb
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback

import trading_common as common

BASE_SAC = {
    "learning_rate": 3e-4, "gamma": 0.99, "buffer_size": 100_000,
    "learning_starts": 1_000, "batch_size": 256, "tau": 0.005,
    "train_freq": 1, "gradient_steps": 1, "ent_coef": "auto",
    "policy_kwargs": {"net_arch": [256, 256]}, "device": "cpu",
}


def _case(name, question, env=None, loss_multiplier=1.0, **parameters):
    return {"name": name, "question": question, "parameters": parameters,
            "env": env or {}, "loss_multiplier": loss_multiplier}


EXPERIMENTS = [
    _case("reference20", "Réentraîner avec un seuil de 20 points."),
    _case("seuil05", "Comparer au seuil initial de 5 points.", env={"rebalance_threshold": .05}),
    _case("seuil10", "Mesurer un seuil intermédiaire.", env={"rebalance_threshold": .10}),
    _case("seuil30", "Vérifier si un seuil plus élevé limite trop les décisions.", env={"rebalance_threshold": .30}),
    _case("alpha_auto001", "Démarrer avec un poids d’entropie plus faible.", ent_coef="auto_0.01"),
    _case("alpha0001", "Fixer un faible poids d’entropie.", ent_coef=.001),
    _case("alpha001", "Comparer à un poids d’entropie fixe plus élevé.", ent_coef=.01),
    _case("entropie_cible_m2", "Tester une cible d’entropie plus basse.", target_entropy=-2.0),
    _case("gamma095", "Donner davantage de poids aux gains proches.", gamma=.95),
    _case("gamma098", "Tester un horizon intermédiaire.", gamma=.98),
    _case("amorçage10000", "Collecter davantage de transitions avant les mises à jour.", learning_starts=10_000),
    _case("batch128", "Mesurer l’effet d’un batch plus petit.", batch_size=128),
    _case("reseau64", "Réduire la capacité et le coût de calcul.", policy_kwargs={"net_arch": [64, 64]}),
    _case("reseau128", "Tester une capacité intermédiaire.", policy_kwargs={"net_arch": [128, 128]}),
    _case("tau001", "Actualiser plus vite les réseaux cibles.", tau=.01),
    _case("pertes_x15", "Observer l’effet d’une pénalité accrue sur les pertes.", loss_multiplier=1.5),
    _case("pertes_x2", "Vérifier si une punition plus forte conduit au cash.", loss_multiplier=2.0),
    _case("lr1e4", "Réexaminer le taux plus faible avec le seuil de 20 points.", learning_rate=1e-4),
    _case("croise_auto_gamma098", "Croiser initialisation d’entropie et horizon.", ent_coef="auto_0.01", gamma=.98),
    _case("croise_alpha_gamma095", "Croiser faible entropie et gains proches.", ent_coef=.001, gamma=.95),
    _case("croise_seuil30_auto", "Combiner un seuil élevé et une entropie initiale faible.", env={"rebalance_threshold": .30}, ent_coef="auto_0.01"),
    _case("croise_petit_amorcage", "Combiner petit réseau, collecte initiale et entropie.", policy_kwargs={"net_arch": [64, 64]}, learning_starts=10_000, ent_coef="auto_0.01"),
    _case("croise_pertes_auto", "Mesurer la pénalité de perte avec une autre entropie.", loss_multiplier=1.5, ent_coef="auto_0.01"),
    _case("croise_reseau_batch", "Croiser horizon, capacité et batch.", gamma=.98, policy_kwargs={"net_arch": [128, 128]}, batch_size=128),
]


def experiment_table(experiments=EXPERIMENTS):
    return pd.DataFrame({"configuration": item["name"], "hypothese": item["question"],
                         "SAC": json.dumps(item["parameters"], ensure_ascii=False),
                         "environnement": json.dumps(item["env"]),
                         "pertes_multipliees_par": item["loss_multiplier"]}
                        for item in experiments)


def training_reward(history, scale=100.0, loss_multiplier=1.0):
    reward = common.portfolio_reward(history, scale)
    return reward * loss_multiplier if reward < 0 else reward


def _save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    temporary.replace(path)


def _dataset_signature(data_dir):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(data_dir).glob("*.pkl"))}


class _TrainingLog(BaseCallback):
    def __init__(self, run):
        super().__init__()
        self.run, self.counts = run, Counter()

    def _on_step(self):
        info = self.locals["infos"][0]
        if info["step"] == 1:
            self.asset = Path(self.training_env.get_attr("name")[0]).stem
        self.counts[self.asset] += 1
        if self.run is not None and (self.num_timesteps % 1000 == 0 or self.locals["dones"][0]):
            metrics = {"train/portfolio_value": float(info["portfolio_valuation"])}
            for key in ("train/actor_loss", "train/critic_loss", "train/ent_coef"):
                if key in self.model.logger.name_to_value:
                    metrics[key] = float(self.model.logger.name_to_value[key])
            if self.locals["dones"][0]:
                metrics["train/episode_reward"] = info["episode"]["r"]
            self.run.log(metrics, step=self.num_timesteps)
        return True


def _ranking(folder, entries, capital):
    scores = {}
    for name in entries:
        path = folder / name / "seeds_validation.csv"
        if path.exists():
            frame = pd.read_csv(path, index_col="seed")
            if set(frame.index) == set(common.SEEDS):
                scores[name] = frame
    if not scores:
        return pd.DataFrame()
    result = common.rank_trials(scores, capital)
    for name, frame in scores.items():
        result.loc[name, "graines_positives"] = int((frame.agent > capital).sum())
        result.loc[name, "frais_moyens"] = frame.agent_fees.mean()
        if "agent_stop_exits" in frame:
            result.loc[name, "stops_suiveurs_moyens"] = frame.agent_stop_exits.mean()
        result.loc[name, "transactions_moyennes"] = frame.agent_trades.mean()
        result.loc[name, "exposition_moyenne_pct"] = 100 * frame.agent_exposure.mean()
        result.loc[name, "drawdown_moyen_par_actif_pct"] = frame.agent_max_drawdown_pct.mean()
        result.loc[name, "buy_hold_return_pct"] = 100 * (frame.buy_and_hold.mean() / capital - 1)
    result.to_csv(folder / "classement.csv")
    return result


def _report(folder, rankings, state):
    lines = ["# Campagne SAC exploratoire", "",
             "Les scores utilisent la validation et les neuf actifs, avec trois graines par configuration.",
             "La pénalité éventuelle porte sur l’apprentissage ; le score reste le rendement net du portefeuille.",
             "Les budgets supplémentaires sont à déclarer dans la comparaison avec PPO.", ""]
    for stage, ranking in rankings.items():
        lines += [f"## {stage}", ""]
        if ranking.empty:
            lines += ["Les trois graines d’une configuration ne sont pas encore toutes évaluées.", ""]
            continue
        columns = ["mean_return_pct", "std_return_pct", "graines_positives", "frais_moyens", "transactions_moyennes"]
        lines += ["| Configuration | Rendement moyen % | Écart-type en points | Graines positives | Frais moyens | Transactions moyennes |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for name, row in ranking.iterrows():
            lines.append("| " + str(name) + " | " + " | ".join(f"{row[c]:.2f}" for c in columns) + " |")
        best = ranking.iloc[0]
        lines += ["", f"Meilleure moyenne à cette étape : {ranking.index[0]}, {best.mean_return_pct:+.2f} % ; "
                  f"Buy and Hold : {best.buy_hold_return_pct:+.2f} %.", ""]
    completed = sum(len(item.get("models", {})) for entries in state["stages"].values() for item in entries.values())
    transitions = sum(sum(item.get("training_steps", {}).values())
                      for entries in state["stages"].values() for item in entries.values())
    lines += [f"Modèles sauvegardés : {completed}. Transitions réellement entraînées : {transitions}.", "",
              "Les classements sont établis uniquement sur les configurations ayant leurs trois graines évaluées.",
              f"Les résultats à {state['settings']['screen_steps']} transitions servent au tri ; "
              f"la confirmation à {state['settings']['confirm_steps']} constitue une nouvelle mesure.",
              "Un tri précoce peut écarter un réglage qui apprend plus lentement.",
              "Les fichiers CSV contiennent le détail par actif, les frais, l’exposition et le drawdown."]
    (folder / "rapport.md").write_text("\n".join(lines) + "\n")


def run_campaign(campaign_dir="outputs/sac-large-20261210", data_dir="data", *,
                 screen_steps=50_000, confirm_steps=200_000, top_k=2, max_hours=3.5,
                 experiments=None, base_parameters=None, base_config=None, log_to_wandb=True):
    experiments = deepcopy(EXPERIMENTS if experiments is None else experiments)
    base_parameters = deepcopy(BASE_SAC if base_parameters is None else base_parameters)
    base_config = base_config or common.TradingConfig(rebalance_threshold=.20)
    if max_hours <= 0 or not 1 <= top_k <= len(experiments) or screen_steps <= 0 or confirm_steps <= 0:
        raise ValueError("Vérifier le budget et le nombre de configurations à confirmer.")
    if len({item["name"] for item in experiments}) != len(experiments):
        raise ValueError("Les noms des configurations doivent être distincts.")
    if any(item["loss_multiplier"] < 1 for item in experiments):
        raise ValueError("Le multiplicateur de perte doit être au moins égal à 1.")
    torch.set_num_threads(1)
    data = common.prepare_data(data_dir, base_config)
    dataset_signature = _dataset_signature(data_dir)
    settings = {"experiments": experiments, "parameters": base_parameters,
                "environment": asdict(base_config), "seeds": list(common.SEEDS),
                "screen_steps": screen_steps, "confirm_steps": confirm_steps, "top_k": top_k,
                "dataset": dataset_signature,
                "shared_module": data.metadata()["shared_module_sha256"],
                "trading_rules": data.metadata()["trading_rules_sha256"],
                "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    signature = common.configuration_id(settings)
    folder = Path(campaign_dir)
    folder.mkdir(parents=True, exist_ok=True)
    state_path = folder / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "signature": signature, "settings": settings, "stages": {"screen": {}, "confirm": {}},
    }
    if state["signature"] != signature:
        raise ValueError("La campagne sauvegardée utilise d’autres réglages ou données. Choisir un nouveau dossier.")
    _save(state_path, state)
    experiment_table(experiments).to_csv(folder / "plan.csv", index=False)
    deadline = monotonic() + 3600 * max_hours
    if log_to_wandb:
        wandb.login()

    def run_trial(stage, item, steps):
        name = item["name"]
        parameters = {**deepcopy(base_parameters), **deepcopy(item["parameters"])}
        config = replace(base_config, **item["env"])
        digest = common.configuration_id({"campaign": signature, "name": name, "stage": stage, "steps": steps})
        group = f"{folder.name}-{stage}-{name}-{digest}"
        entry = state["stages"][stage].setdefault(name, {"models": {}, "group": group})
        trained = False
        for seed in common.SEEDS:
            key = str(seed)
            if key in entry["models"] and Path(entry["models"][key]).exists():
                continue
            if monotonic() >= deadline:
                return False
            run_data = replace(data, config=replace(config, seed=seed))
            metadata = {**run_data.metadata(), **deepcopy(parameters), "seed": seed,
                        "algorithm": "SAC", "trial_name": name, "configuration_id": digest,
                        "group": group, "search_id": folder.name, "stage": stage,
                        "purpose": "exploration", "total_timesteps": steps,
                        "loss_multiplier": item["loss_multiplier"], "hypothesis": item["question"]}
            reward = partial(training_reward, scale=config.reward_scale, loss_multiplier=item["loss_multiplier"])
            env = common.create_training_env(run_data, folder / "train", reward_function=reward)
            print(f"{stage} — {name} — graine {seed} — {steps} transitions", flush=True)
            context = (wandb.init(entity=common.WANDB_ENTITY, project=common.WANDB_PROJECT,
                                  group=group, name=f"sac-{stage}-{name}-{digest}-train-seed-{seed}",
                                  job_type="train", config=metadata) if log_to_wandb else nullcontext(None))
            try:
                with context as run:
                    model = SAC("MlpPolicy", env, verbose=0, **{**deepcopy(parameters), "seed": seed})
                    callback = _TrainingLog(run)
                    model.learn(total_timesteps=steps, callback=callback)
                    if set(callback.counts) != set(data.assets):
                        raise ValueError("Budget trop court : des actifs n’ont pas été vus.")
                    model_dir = Path("models") / (run.id if run is not None else f"local-{uuid4().hex[:8]}")
                    model_dir.mkdir(parents=True, exist_ok=True)
                    model.save(model_dir / "sac.zip")
                    common.save_preprocessing(run_data, model_dir)
                    metadata["training_steps"] = model.num_timesteps
                    _save(model_dir / "training_config.json", metadata)
                    entry["models"][key] = str(model_dir / "sac.zip")
                    entry.setdefault("training_steps", {})[key] = model.num_timesteps
                    trained = True
                    if run is not None:
                        run.summary["steps_by_asset"] = dict(callback.counts)
                        run.summary["training_steps"] = model.num_timesteps
                    _save(state_path, state)
            finally:
                env.close()
        destination = folder / stage / name
        if trained or not (destination / "seeds_validation.csv").exists():
            evaluation_data = replace(data, config=config)
            common.evaluate_seeds(SAC, entry["models"], evaluation_data, "validation", destination,
                                  algorithm="SAC", group=group, log_to_wandb=log_to_wandb, include_metrics=True)
        return True

    rankings = {}
    for item in experiments:
        complete = run_trial("screen", item, screen_steps)
        rankings["screen"] = _ranking(folder / "screen", state["stages"]["screen"], base_config.portfolio_initial_value)
        _report(folder, rankings, state)
        if not complete:
            print("Budget atteint. Relancer la cellule pour reprendre les modèles manquants.", flush=True)
            return rankings
    selected = list(rankings["screen"].head(top_k).index)
    state["selected"] = selected
    _save(state_path, state)
    by_name = {item["name"]: item for item in experiments}
    for name in selected:
        complete = run_trial("confirm", by_name[name], confirm_steps)
        rankings["confirm"] = _ranking(folder / "confirm", state["stages"]["confirm"], base_config.portfolio_initial_value)
        _report(folder, rankings, state)
        if not complete:
            print("Budget atteint pendant la confirmation. Relancer la cellule pour reprendre.", flush=True)
            return rankings
    print(f"Campagne terminée. Rapport : {folder / 'rapport.md'}", flush=True)
    return rankings


def evaluate_final_test(campaign_dir="outputs/sac-large-20261210", data_dir="data", log_to_wandb=True):
    folder = Path(campaign_dir)
    state = json.loads((folder / "state.json").read_text())
    selected = state.get("selected", [])
    if len(selected) != state["settings"]["top_k"] or any(
            not (folder / "confirm" / name / "seeds_validation.csv").exists() for name in selected):
        raise ValueError("Terminer les confirmations avant de lancer le test final.")
    if _dataset_signature(data_dir) != state["settings"]["dataset"]:
        raise ValueError("Les données ont changé depuis les entraînements.")
    ranking = pd.read_csv(folder / "confirm/classement.csv", index_col="configuration")
    name = ranking.index[0]
    item = next(item for item in state["settings"]["experiments"] if item["name"] == name)
    config = replace(common.TradingConfig(**state["settings"]["environment"]), **item["env"])
    data = common.prepare_data(data_dir, config)
    if data.metadata()["shared_module_sha256"] != state["settings"]["shared_module"]:
        raise ValueError("Le module commun a changé depuis cette campagne.")
    if data.metadata()["trading_rules_sha256"] != state["settings"].get("trading_rules"):
        raise ValueError("Les règles de trading ont changé depuis cette campagne.")
    entry = state["stages"]["confirm"][name]
    return common.evaluate_seeds(SAC, entry["models"], data, "test", folder / "test",
                                 algorithm="SAC", group=entry["group"], log_to_wandb=log_to_wandb,
                                 include_metrics=True)
