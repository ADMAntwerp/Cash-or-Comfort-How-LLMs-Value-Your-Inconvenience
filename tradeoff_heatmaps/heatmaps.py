#!/venv_llm_trade_offs/bin/python3
"""
Script to plot the results of the experiments and make tables.
"""
import pickle
from pathlib import Path
from utils.utils import make_heat_maps, combine_charts


def make_tradeoff_heatmaps(args, model_version=None, output_dir=None, state=False, combined=True):
    print("\nArguments in use:")
    for key, value in args.items():
        if key in ("api_keys", "prompt", "x_labels", "trade_off_values"):
            continue
        print(f"\t{key}: {value}")


    if not state:
        data_dir = Path(args["output_dir"]) / args["prompt_type"] / args["experiment_name"]
        for fname in ("data_log.pkl", "data.pkl"):
            p = data_dir / fname
            if p.exists():
                data_path = p
                break
        else:
            raise FileNotFoundError(f"No .pkl file found in {data_dir}")

        with open(data_path, "rb") as f:
            data = pickle.load(f)
        print(f"Loading data from: {data_path}")
    else:
        data = state

    for model in data.keys():
        df = data[model]
        if df is None:
            print(f"Skipping plotting for {model} model due to lack of valid data.")
            continue
        plots_dir, plot_file = make_heat_maps(args, df, model, model_version)

    if combined:
        out_dir = combine_charts(args, plots_dir, output_dir)
        return out_dir
    else:
        return plot_file
