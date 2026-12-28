"""Command-line interface for the same API used by Python callers."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
from . import clean, evaluate, list_models, load_audio


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, np.ndarray):
        return _jsonable(obj.tolist())
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def main(argv=None):
    parser = argparse.ArgumentParser(prog="cleanbleed")
    commands = parser.add_subparsers(dest="command", required=True)
    models = commands.add_parser("models", help="List model support and requirements")
    models.add_argument("--channels", type=int)
    remove = commands.add_parser("remove", help="Clean ordered microphone recordings")
    remove.add_argument("inputs", nargs="+", help="One multichannel file or ordered mono files")
    remove.add_argument("-o", "--output", required=True)
    remove.add_argument("--model", default="kamir")
    remove.add_argument("--checkpoint")
    remove.add_argument("--graph-output", help="GIRNet predicted A matrices in JSON; no references")
    remove.add_argument("--repo-path")
    remove.add_argument("--predictor", help="Explicit local module:function for an already configured inference callable")
    remove.add_argument("--model-options", default="{}", help="JSON object")
    remove.add_argument("--postprocess", choices=["none", "residual"], default="none")
    remove.add_argument("--postprocess-options", default="{}", help="JSON object")
    score = commands.add_parser("evaluate", help="Evaluate synchronized ordered reference and estimate WAVs")
    score.add_argument("--reference", nargs="+", required=True)
    score.add_argument("--estimate", nargs="+", required=True)
    score.add_argument("--mixture", nargs="+")
    score.add_argument("--filter-length", type=int, default=512)
    score.add_argument("--max-delay", type=int, default=0, help="SIR(B) alignment search, samples")
    score.add_argument("--regularization", type=float, default=1e-3)
    score.add_argument("-o", "--output", help="JSON output path")
    args = parser.parse_args(argv)
    try:
        if args.command == "models":
            for model in list_models(channels=args.channels):
                print(f"{model.name:9} [{model.input_mode}; {model.status}] {model.description}")
            return 0
        if args.command == "remove":
            options = json.loads(args.model_options)
            post = json.loads(args.postprocess_options)
            if not isinstance(options, dict) or not isinstance(post, dict):
                raise ValueError("Model and postprocessing options must be JSON objects")
            if args.predictor:
                module, sep, function = args.predictor.partition(":")
                if not sep:
                    raise ValueError("--predictor must be module:function")
                options["predictor"] = getattr(importlib.import_module(module), function)
            if args.checkpoint is not None:
                options["checkpoint"] = args.checkpoint
            if args.repo_path is not None:
                options["repo_path"] = args.repo_path
            result = clean(args.inputs, model=args.model, model_options=options,
                           postprocess=args.postprocess, postprocess_options=post)
            if args.graph_output:
                if result.bleed_A is None:
                    raise ValueError("Selected model did not return a bleed graph")
                Path(args.graph_output).write_text(json.dumps(_jsonable({"A": result.bleed_A, "A_windows": result.bleed_A_windows, "intervals_seconds": result.bleed_A_times}), indent=2)+"\n")
            result.save(args.output)
            print(f"Saved {args.output} ({result.audio.shape[0]} tracks, {result.sample_rate} Hz)")
            return 0
        ref, sr = load_audio(args.reference)
        est, sr2 = load_audio(args.estimate)
        mix, sr3 = load_audio(args.mixture) if args.mixture else (None, sr)
        if sr != sr2 or sr != sr3:
            raise ValueError("Evaluation inputs must share the sample rate")
        result = evaluate(ref, est, mixture=mix, bleed_options={"filter_length": args.filter_length,
                          "regularization": args.regularization, "max_delay": args.max_delay})
        result["sample_rate"] = sr
        result["fir_filter_length"] = args.filter_length
        result["fir_max_delay_samples"] = args.max_delay
        result["fir_regularization"] = args.regularization
        content = json.dumps(_jsonable(result), indent=2, allow_nan=False)
        if args.output:
            Path(args.output).write_text(content+"\n")
        else:
            print(content)
        return 0
    except (ValueError, TypeError, OSError, ImportError, RuntimeError, NotImplementedError, AttributeError, KeyError) as exc:
        parser.exit(2, f"cleanbleed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
