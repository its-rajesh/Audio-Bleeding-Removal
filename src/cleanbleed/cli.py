"""Command-line interface for the same API used by Python callers."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
from . import clean, evaluate, list_models, load_audio, list_pretrained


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
    remove.add_argument("--graph-output", help="Reference-free bleed matrix A (GIRNet or KAMIR) in JSON")
    remove.add_argument("--repo-path")
    remove.add_argument("--predictor", help="Explicit local module:function for an already configured inference callable")
    remove.add_argument("--model-options", default="{}", help="JSON object")
    remove.add_argument("--stems", nargs="+", help="CAE: per-stem models in microphone order, e.g. vocals bass")
    remove.add_argument("--device", help="cpu, cuda, cuda:1 ... (pretrained models)")
    remove.add_argument("--postprocess", choices=["auto", "cleanbleed", "residual", "none"], default="auto",
                        help="auto (default): CleanBleed post-filter for >= 2 tracks; none: raw model output")
    remove.add_argument("--postprocess-options", default="{}", help="JSON object")
    pre = commands.add_parser("download", help="Download pretrained weights into the cache")
    pre.add_argument("names", nargs="*", help="default: all")
    tune = commands.add_parser("finetune", help="Fine-tune a pretrained model on paired recordings")
    tune.add_argument("data", help="Folder of item folders, each holding the mixture and target files")
    tune.add_argument("--model", default="girnet", help="Pretrained name or saved .pt")
    tune.add_argument("--mixture", default="mixture.wav")
    tune.add_argument("--target", default="target.wav")
    tune.add_argument("--stems", nargs="+")
    tune.add_argument("--epochs", type=int, default=10)
    tune.add_argument("--steps-per-epoch", type=int, default=100)
    tune.add_argument("--batch-size", type=int, default=2)
    tune.add_argument("--lr", type=float, default=3e-5)
    tune.add_argument("--segment-seconds", type=float)
    tune.add_argument("--freeze", nargs="*", default=[])
    tune.add_argument("--device")
    tune.add_argument("-o", "--output", required=True, help="Output .pt (best validation weights)")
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
            print(f"{'model':20} {'tracks':7} {'mic order':28} {'rate':6} {'status':16} domain / notes")
            for m in list_models(channels=args.channels):
                tracks = str(m.channels) if m.channels else ("1+" if m.input_mode == "both" else "1" if m.input_mode == "single" else "2+")
                order = ", ".join(m.stems) if m.stems else "any"
                rate = f"{m.sample_rate//1000 if m.sample_rate % 1000 == 0 else m.sample_rate/1000}k" if m.sample_rate else "any"
                print(f"{m.name:20} {tracks:7} {order:28} {rate:6} {m.status:16} {m.domain}; {m.description}")
            return 0
        if args.command == "download":
            from .hub import download
            for info in list_pretrained():
                if not args.names or info.name in args.names:
                    print(f"{info.name}: {download(info.name)}")
            return 0
        if args.command == "finetune":
            from . import from_pretrained, load_pairs
            mixtures, targets, sr = load_pairs(args.data, mixture=args.mixture, target=args.target)
            kw = {"stems": args.stems} if args.stems else {}
            model = from_pretrained(args.model, device=args.device, **kw)
            model.finetune(mixtures, targets, sr, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch,
                           batch_size=args.batch_size, lr=args.lr, segment_seconds=args.segment_seconds,
                           freeze=tuple(args.freeze), save_best=args.output)
            model.save_pretrained(args.output)
            print(f"Saved {args.output}; use --model {args.output} with 'cleanbleed remove'")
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
            if args.stems:
                options["stems"] = args.stems
            if args.device:
                options["device"] = args.device
            model = args.model
            if model.endswith(".pt"):
                from . import from_pretrained
                model = from_pretrained(model, **{k: options.pop(k) for k in ("stems", "device") if k in options})
            result = clean(args.inputs, model=model, model_options=options,
                           postprocess=args.postprocess, postprocess_options=post)
            if args.graph_output:
                if result.bleed_A is None:
                    raise ValueError("Selected model did not return a bleed graph")
                Path(args.graph_output).write_text(json.dumps(_jsonable({"kind": result.bleed_A_kind, "A": result.bleed_A, "A_windows": result.bleed_A_windows, "intervals_seconds": result.bleed_A_times}), indent=2)+"\n")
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
