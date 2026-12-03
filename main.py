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
from utils.utils import download_latest_images, get_latest_image, retrieve_latest_model, load_config, push_image_to_huggingface, combine_charts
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


def set_output(name, value):
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as f:
            f.write(f"{name}={value}\n")


def combine_and_push_heatmaps():
    log.info("combine_and_push_heatmaps() started")

    models = ["claude", "mistral", "llama", "deepseek", "gemini", "gpt"]
    directory = 'heatmap/'

    _ = download_latest_images(api_key_huggingface, models, dest_dir=directory)

    _ = combine_charts(args=load_config(), plot_dir=directory, output_name=f"{directory}/heatmap.png")

    push_image_to_huggingface(f"{directory}/heatmap.png", api_key_huggingface, heatmap=True)

def run():
    log.info("main() started")

    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yml")
    p.add_argument("--model")
    ci_args = p.parse_args(sys.argv[2:])

    args = load_config()

    if github_actions:
        args["api_keys"]["OpenRouter"] = api_key_open_router
        args["api_keys"]["Huggingface"] = api_key_huggingface
        args["api_keys"]["OpenAI"] = api_key_open_ai

        args["models"] = [ci_args.model]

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

        set_output("update", "true")

    log.info(f"Saved plot for model {model_version} with file name {plot_file}")


if __name__ == "__main__":
    command = sys.argv[1]
    {"combine": combine_and_push_heatmaps, "run": run}[command]()
