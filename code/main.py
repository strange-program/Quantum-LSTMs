import argparse
import shutil
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import hydra
import numpy as np
import psutil
import rootutils
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as ls
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import DictConfig, open_dict
from rich import traceback
from rich.prompt import Prompt

rootutils.autosetup()
traceback.install()

from models.cQLSTM import cQLSTM
from models.cLSTM import cLSTM
from models.LSTM import LSTM
from models.QLSTM import QLSTM
from models.my_models_1 import *
from models.my_models_2 import *
from models.my_models_3 import *

from modules.callback import custom_callbacks
from modules.data import CustomDataModule
from modules.model import LitModel
from modules.scheduler import scheduler_with_warmup


@contextmanager
def measure_resources(label, interval=0.1):
    process = psutil.Process()

    def process_tree_pss():
        pss = process.memory_full_info().pss
        try:
            children = process.children(recursive=True)
        except psutil.NoSuchProcess:
            children = []
        for child in children:
            try:
                pss += child.memory_full_info().pss
            except psutil.NoSuchProcess:
                continue
        return pss

    def gpu_memory_used():
        usage = {}
        if torch.cuda.is_available():
            for device in range(torch.cuda.device_count()):
                free, total = torch.cuda.mem_get_info(device)
                usage[device] = total - free
        return usage

    baseline_ram = process_tree_pss()
    peak_ram = baseline_ram
    baseline_gpu = gpu_memory_used()
    peak_gpu = baseline_gpu.copy()
    stop = threading.Event()
    monitor_errors = []

    def sample():
        nonlocal peak_ram
        while not stop.wait(interval):
            try:
                peak_ram = max(peak_ram, process_tree_pss())
                for device, used in gpu_memory_used().items():
                    peak_gpu[device] = max(peak_gpu.get(device, used), used)
            except (psutil.Error, RuntimeError) as exc:
                monitor_errors.append(exc)
                stop.set()

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield
    finally:
        stop.set()
        sampler.join()
        peak_ram = max(peak_ram, process_tree_pss())
        final_gpu = gpu_memory_used()
        for device, used in final_gpu.items():
            peak_gpu[device] = max(peak_gpu.get(device, used), used)

        mib = 1024**2
        print(
            f"{label} RAM (process-tree PSS): peak {peak_ram / mib:.1f} MiB; "
            f"increase from start {(peak_ram - baseline_ram) / mib:.1f} MiB"
        )
        if baseline_gpu:
            for device, peak in peak_gpu.items():
                baseline = baseline_gpu[device]
                print(
                    f"{label} GPU {device} memory: peak {peak / mib:.1f} MiB; "
                    f"increase from start {(peak - baseline) / mib:.1f} MiB"
                )
        else:
            print(f"{label} GPU memory: CUDA unavailable")

        if monitor_errors and sys.exc_info()[0] is None:
            raise RuntimeError(
                f"{label} resource monitoring failed"
            ) from monitor_errors[0]



@hydra.main(config_path="./configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig) -> None:
    # Set precision
    torch.set_float32_matmul_precision("high")

    # Set seed
    if cfg["set_seed"]:
        seed_everything(seed=cfg["set_seed"], workers=True)

    # Define dataset
    dataset = CustomDataModule(**cfg["data"])

    # Define model
    # model = cQLSTM(
    #     input_size=9,
    #     hidden_size=128,
    #     decay_rate=0.1,
    #     n_qubits=4
    # )

    model = modelN5_2(
        input_size=9,
        hidden_size=128,
        decay_rate=0.1,
        n_qubits=4,
        n_qlayers=1,
    )

    # Setup loss
    loss = nn.SmoothL1Loss()

    # Setup optimizer
    optimizer = optim.AdamW(params=model.parameters(), **cfg["optimizer"])

    # Setup scheduler
    scheduler = scheduler_with_warmup(
        scheduler=ls.CosineAnnealingLR(
            optimizer=optimizer, T_max=cfg["trainer"]["max_epochs"]
        ),
        **cfg["scheduler"],
    )

    # Lightning model
    lit_model = LitModel(
        model=model,
        output_size=cfg["data"]["n_future"],
        criterion=loss,
        optimizer=[optimizer],
        scheduler=[scheduler],
        **cfg["model"],
    )

    # Save config
    with open_dict(cfg):
        cfg["model"]["name"] = model._get_name()
        cfg["logger"]["name"] = cfg["logger"]["name"] or model._get_name()
        if hasattr(model, "version"):
            cfg["model"]["version"] = model.version
    lit_model.save_hparams(cfg)

    # Config logger
    logger = TensorBoardLogger(default_hp_metric=False, **cfg["logger"])
    if Path(logger.log_dir).exists():
        choice = Prompt.ask(
            f'Log directory [green]"{logger.log_dir}"[/] exists! [red]Overwrite[/]?',
            choices=["y", "n"],
        )
        shutil.rmtree(logger.log_dir) if choice == "y" else exit(1)

    # Lightning callbacks
    callbacks = custom_callbacks()
    if "early_stopping" in cfg and not any(
        isinstance(callback, EarlyStopping) for callback in callbacks
    ):
        callbacks.append(EarlyStopping(**cfg["early_stopping"]))

    # Lightning trainer
    trainer = Trainer(logger=logger, callbacks=callbacks, **cfg["trainer"])

    # Lightning tuner
    # tuner = Tuner(trainer)

    # Auto-scale batch size by growing it exponentially
    # tuner.scale_batch_size(lit_model, datamodule=dataset)

    # Training
    #with measure_resources("Training"):
    trainer.fit(lit_model, dataset)

    # Testing
    trainer.validate(lit_model, dataset)

    # Evaluate average inference time for 50 validation sequences.
    lit_model.eval()
    times = []
    with measure_resources("Inference"):
        for i in range(50):
            X, y = dataset.val_set[86 + 24 * i : 86 + 24 * (i + 1)]

            if X.is_cuda:
                torch.cuda.synchronize(X.device)
            inference_start = time.perf_counter()
            with torch.inference_mode():
                out = np.array(lit_model(X).detach().cpu())
            if X.is_cuda:
                torch.cuda.synchronize(X.device)
            times.append(time.perf_counter() - inference_start)
    print(f"Inference time: {np.mean(times):.6f} seconds ")


if __name__ == "__main__":
    main()
