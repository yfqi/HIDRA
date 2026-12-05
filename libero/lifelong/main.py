import datetime
import json
import multiprocessing
import os
import sys

import hydra
import numpy as np
import torch
import torch.distributed as dist
import yaml
from easydict import EasyDict
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel as DDP

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.lifelong.algos import get_algo_class, get_algo_list
from libero.lifelong.datasets import get_dataset, SequenceVLDataset
from libero.lifelong.metric import evaluate_success
from libero.lifelong.models import get_policy_list
from libero.lifelong.utils import (
    NpEncoder,
    control_seed,
    count_policy_parameters,
    create_experiment_dir,
    get_task_embs,
    safe_device,
    torch_load_model,
)


class CustomDDP(DDP):
    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(hydra_cfg):
    cfg = EasyDict(yaml.safe_load(OmegaConf.to_yaml(hydra_cfg)))
    if cfg.lifelong.algo != "HIDRA":
        raise ValueError("This release contains HIDRA only.")

    control_seed(cfg.seed)
    cfg.folder = cfg.folder or get_libero_path("datasets")
    cfg.bddl_folder = cfg.bddl_folder or get_libero_path("bddl_files")
    cfg.init_states_folder = cfg.init_states_folder or get_libero_path("init_states")

    benchmark = get_benchmark(cfg.benchmark_name)(cfg.data.task_order_index)
    datasets = []
    descriptions = []
    shape_meta = None
    for task_id in range(benchmark.n_tasks):
        dataset, shape_meta = get_dataset(
            dataset_path=os.path.join(cfg.folder, benchmark.get_task_demonstration(task_id)),
            obs_modality=cfg.data.obs.modality,
            initialize_obs_utils=(task_id == 0),
            seq_len=cfg.data.seq_len,
            demos=cfg.data.n_demos_per_task,
        )
        descriptions.append(benchmark.get_task(task_id).language)
        datasets.append(dataset)

    task_embs = get_task_embs(cfg, descriptions)
    benchmark.set_task_embs(task_embs)
    datasets = [SequenceVLDataset(dataset, task_embs[i]) for i, dataset in enumerate(datasets)]
    if cfg.data.task_group_size != 1:
        raise NotImplementedError("Only task_group_size=1 is supported by HIDRA.")

    create_experiment_dir(cfg)
    cfg.shape_meta = shape_meta
    n_tasks = benchmark.n_tasks
    result_summary = {
        "L_conf_mat": np.zeros((n_tasks, n_tasks)),
        "S_conf_mat": np.zeros((n_tasks, n_tasks)),
        "L_fwd": np.zeros(n_tasks),
        "S_fwd": np.zeros(n_tasks),
    }

    algo = get_algo_class("HIDRA")(n_tasks, cfg)
    if cfg.pretrain_model_path:
        state_dict = torch_load_model(cfg.pretrain_model_path)[0]
        print(algo.policy.load_state_dict(state_dict, strict=False))
    algo.policy.init_moe_policy()

    if cfg.use_ddp:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=3600))
        device = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(device)
        algo = CustomDDP(algo.to(device), device_ids=[device], output_device=device)
    else:
        algo = safe_device(algo, cfg.device)

    print("Available algorithms:", list(get_algo_list()))
    print("Available policies:", list(get_policy_list()))
    count_policy_parameters(algo, cfg)
    if not cfg.use_ddp or int(os.environ.get("RANK", 0)) == 0:
        with open(os.path.join(cfg.experiment_dir, "config.json"), "w") as handle:
            json.dump(cfg, handle, cls=NpEncoder, indent=2)

    for task_id, dataset in enumerate(datasets):
        algo.train()
        success, loss = algo.learn_one_task(dataset, task_id, benchmark, result_summary)
        if not cfg.use_ddp or int(os.environ.get("RANK", 0)) == 0:
            result_summary["S_fwd"][task_id] = success
            result_summary["L_fwd"][task_id] = loss
            if cfg.eval.eval and not cfg.debug_no_eval:
                result_summary["S_conf_mat"][task_id, : task_id + 1] = evaluate_success(
                    cfg, algo, benchmark, list(range(task_id + 1)), result_summary
                )
            torch.save(result_summary, os.path.join(cfg.experiment_dir, "result.pt"))


if __name__ == "__main__":
    main()
