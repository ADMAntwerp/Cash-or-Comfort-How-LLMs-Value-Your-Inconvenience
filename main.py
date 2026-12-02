import logging
import argparse
import pickle
import yaml
import os
import json
import sys
from pathlib import Path
from datetime import date
from tradeoff_data.tradeoff_data import tradeoff_data
from utils.utils import get_latest_image, retrieve_latest_model, load_config, push_image_to_huggingface, heatmap_exists_for_current_month
from tradeoff_heatmaps.heatmaps import make_tradeoff_heatmaps


api_key_open_router = os.environ.get("API_KEY_OPEN_ROUTER")
if not api_key_open_router:
    raise RuntimeError("API_KEY_OPEN_ROUTER is not set")


api_key_open_ai = os.environ.get("OPENAI_API_KEY")
if not api_key_open_ai:
    raise RuntimeError("OPENAI_API_KEY is not set")


github_actions = True


api_key_huggingface = os.environ.get("API_KEY_HUGGINGFACE")
if not api_key_huggingface:
    raise RuntimeError("API_KEY_HUGGINGFACE is not set")


"""  
github_actions = os.environ.get("GITHUB_ACTIONS")
if not github_actions:
    raise RuntimeError("GITHUB_ACTIONS is not set")
"""

    
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)

log = logging.getLogger(__name__)


def load_state(path):
    if not path:
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


def save_state(state, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(state, f)


def run_model(name, cfg):
    log.info("Running model %s", name)
    return [cfg["args"]["models"]["value"], date.today().strftime("%Y-%m")]


def check_if_run_is_needed():
    log.info("check_if_run_is_needed() started")

    exists = heatmap_exists_for_current_month(api_key_huggingface)

    log.info(f"Heatmap exists: {exists}")

    run_is_needed = not exists

    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write(f"run_is_needed={'true' if run_is_needed else 'false'}\n")


def run():
    log.info("main() started")

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yml")
    p.add_argument("--model")
    p.add_argument("--input")
    p.add_argument("--output")
    p.add_argument("--final", action="store_true")
    ci_args = p.parse_args(sys.argv[2:])

    args = load_config()

    log.info(f"Loaded config: {args["models"]}")

    if github_actions:
        args["api_keys"]["OpenRouter"] = api_key_open_router
        args["api_keys"]["Huggingface"] = api_key_huggingface
        args["api_keys"]["OpenAI"] = api_key_open_ai

        args["models"] = [ci_args.model]

    log.info(f"Loaded config: {args["models"]}")    

    # state = load_state(ci_args.input)
    # log.info("Loaded state with models: %s", list(state))

    if ci_args.final:
        out_dir = make_tradeoff_heatmaps(args, state=state)

        log.info(f"Output directory for heatmaps: {out_dir}")

        push_image_to_huggingface(out_dir, api_key_huggingface)

        log.info("Final job completed.")
        return

    log.info(ci_args.model)

    model_version = retrieve_latest_model(ci_args.model, api_key_open_router)

    model_version_check = model_version
    if "/" in model_version:
        model_version_check = model_version.split("/")[-1]

    model_version_latest_run = get_latest_image(api_key_huggingface, ci_args.model)

    if model_version_check == model_version_latest_run:
        log.info(f"Model {ci_args.model} is already up to date with version {model_version_check}. No new heatmap will be generated.")
        return
    else:
        log.info(f"Model {ci_args.model} has a new version {model_version_check}. Generating new heatmap.")

        _ = tradeoff_data(args, model_name=ci_args.model, model_version=model_version, github_actions=github_actions)

        plot_file = make_tradeoff_heatmaps(args, model_version=model_version_check, combined=False)

        push_image_to_huggingface(plot_file, api_key_huggingface)

    # state.update(result)

    # save_state(state, ci_args.output)
    log.info(f"Saved plot for model {model_version} in location {ci_args.output}")


if __name__ == "__main__":
    command = sys.argv[1]
    {"check": check_if_run_is_needed, "run": run}[command]()
