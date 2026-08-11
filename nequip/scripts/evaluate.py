"""Evaluate a checkpoint from a NequIP training session."""

import argparse
import logging
from pathlib import Path

import torch
from tqdm.auto import tqdm

from nequip.data import AtomicData, Collater, dataset_from_config
from nequip.scripts._logger import set_up_script_logger
from nequip.scripts.train import default_config
from nequip.train import Trainer, Loss, Metrics
from nequip.utils import Config, instantiate, load_file
from nequip.utils._global_options import _set_global_options
from nequip.utils.versions import check_code_version


def _load_trainer_state(path: Path):
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(str(path), map_location="cpu")


def _resolve_model_path(train_dir: Path, model_arg):
    if model_arg is None:
        return train_dir / "best_model.pth"
    if model_arg.is_absolute():
        return model_arg.resolve()

    cwd_path = model_arg.resolve()
    if cwd_path.is_file():
        return cwd_path
    return (train_dir / model_arg).resolve()


def main(args=None, running_as_script: bool = True):
    parser = argparse.ArgumentParser(
        description="Compute metrics on held-out data from a training session."
    )
    parser.add_argument(
        "--train-dir",
        required=True,
        type=Path,
        help=(
            "Checkpoint directory containing config.yaml and best_model.pth; "
            "trainer.pth is needed only when --test-indexes is omitted."
        ),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Checkpoint in --train-dir; defaults to best_model.pth.",
    )
    parser.add_argument(
        "--test-indexes",
        type=Path,
        default=None,
        help="Optional PyTorch, YAML, or JSON file containing test indexes.",
    )
    parser.add_argument(
        "--metrics-config",
        type=Path,
        default=None,
        help="Metrics YAML; defaults to config.yaml in --train-dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Evaluation device; defaults to CUDA when available.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Evaluation batch size.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Log file for metrics and status messages.",
    )
    args = parser.parse_args(args=args)

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    train_dir = args.train_dir.resolve()
    config_path = train_dir / "config.yaml"
    trainer_path = train_dir / "trainer.pth"
    model_path = _resolve_model_path(train_dir, args.model)
    try:
        model_name = model_path.relative_to(train_dir)
    except ValueError as exc:
        raise ValueError("--model must be a checkpoint inside --train-dir") from exc

    device = torch.device(
        args.device
        if args.device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if running_as_script:
        set_up_script_logger(args.log)
    logger = logging.getLogger("nequip-evaluate")
    logger.setLevel(logging.INFO)
    logger.info(f"Using device: {device}")

    global_config = Config.from_file(str(config_path), defaults=default_config)
    _set_global_options(global_config)
    check_code_version(global_config)

    logger.info("Loading model...")
    model, model_config = Trainer.load_model_from_training_session(
        traindir=train_dir,
        model_name=model_name,
        device=device,
    )
    model.eval()

    logger.info("Loading original dataset...")
    dataset_is_validation = False
    try:
        dataset = dataset_from_config(model_config, prefix="validation_dataset")
        dataset_is_validation = True
    except KeyError:
        dataset = dataset_from_config(model_config)

    if args.test_indexes is None:
        if not trainer_path.is_file():
            raise FileNotFoundError(
                f"{trainer_path} is required when --test-indexes is omitted"
            )
        trainer_state = _load_trainer_state(trainer_path)
        train_idcs = set(torch.as_tensor(trainer_state["train_idcs"]).tolist())
        val_idcs = set(torch.as_tensor(trainer_state["val_idcs"]).tolist())
        all_idcs = set(range(len(dataset)))
        if dataset_is_validation:
            test_idcs = sorted(all_idcs - val_idcs)
            logger.info(
                f"Using original validation dataset ({len(dataset)} frames) minus "
                f"validation set frames ({len(val_idcs)} frames), yielding a test "
                f"set size of {len(test_idcs)} frames."
            )
        else:
            test_idcs = sorted(all_idcs - train_idcs - val_idcs)
            assert set(test_idcs).isdisjoint(train_idcs)
            logger.info(
                f"Using original training dataset ({len(dataset)} frames) minus "
                f"training ({len(train_idcs)} frames) and validation frames "
                f"({len(val_idcs)} frames), yielding a test set size of "
                f"{len(test_idcs)} frames."
            )
        assert set(test_idcs).isdisjoint(val_idcs)
    else:
        test_idcs = load_file(
            supported_formats=dict(
                torch=["pt", "pth"], yaml=["yaml", "yml"], json=["json"]
            ),
            filename=str(args.test_indexes),
        )
        logger.info(
            f"Using provided test set indexes, yielding a test set size of "
            f"{len(test_idcs)} frames."
        )
    test_idcs = torch.as_tensor(test_idcs, dtype=torch.long)

    metrics_path = args.metrics_config or config_path
    metrics_config = Config.from_file(str(metrics_path))
    metrics_components = metrics_config.get("metrics_components", None)
    if metrics_components is None:
        loss, _ = instantiate(
            builder=Loss,
            prefix="loss",
            positional_args=dict(coeffs=metrics_config.loss_coeffs),
            all_args=metrics_config,
        )
        metrics_components = []
        for key, func in loss.funcs.items():
            params = {"PerSpecies": type(func).__name__.startswith("PerSpecies")}
            metrics_components.append((key, "mae", params))
            metrics_components.append((key, "rmse", params))

    metrics, _ = instantiate(
        builder=Metrics,
        prefix="metrics",
        positional_args=dict(components=metrics_components),
        all_args=metrics_config,
    )
    metrics.to(device=device)

    collater = Collater.for_dataset(dataset, exclude_keys=[])
    logger.info("Starting...")
    with tqdm(total=len(test_idcs), disable=None) as progress:
        for start in range(0, len(test_idcs), args.batch_size):
            indexes = test_idcs[start : start + args.batch_size]
            data = [dataset[int(index)] for index in indexes]
            batch = collater.collate(data).to(device)
            out = model(AtomicData.to_AtomicDataDict(batch))
            with torch.no_grad():
                metrics(out, batch)
            progress.update(batch.num_graphs)

    logger.info("\n--- Final result: ---")
    logger.critical(
        "\n".join(
            f"{k:>20s} = {v:< 20f}"
            for k, v in metrics.flatten_metrics(
                metrics.current_result(),
                type_names=dataset.type_mapper.type_names,
            )[0].items()
        )
    )


if __name__ == "__main__":
    main(running_as_script=True)
