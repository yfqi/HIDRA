import os
import time

import numpy as np
import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.cuda.amp as amp1
from torch.utils.data import DataLoader, RandomSampler, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.optim import AdamW
from sklearn.cluster import KMeans

from libero.lifelong.algos.base import Sequential
from libero.lifelong.datasets import TruncatedSequenceDataset
from libero.lifelong.metric import *
from libero.lifelong.models import *
from libero.lifelong.utils import *

from torch.utils.tensorboard import SummaryWriter

class CustomDDP(DDP):
    
    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

def debug_optim_params(model, optimizer, max_show=50):
    opt_param_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}

    will_update = []
    trainable_not_in_opt = []
    frozen_in_opt = []

    for name, p in model.named_parameters():
        in_opt = (id(p) in opt_param_ids)
        if p.requires_grad:
            if in_opt:
                will_update.append((name, tuple(p.shape)))
            else:
                trainable_not_in_opt.append((name, tuple(p.shape)))
        else:
            if in_opt:
                frozen_in_opt.append((name, tuple(p.shape)))

    print("\n==== Optimizer Debug (before backward) ====")
    print(f"lr(s): {[g.get('lr', None) for g in optimizer.param_groups]}")
    print(f"will_update (requires_grad & in optimizer): {len(will_update)}")
    print(f"trainable_but_NOT_in_optimizer: {len(trainable_not_in_opt)}")
    print(f"frozen_but_IN_optimizer: {len(frozen_in_opt)}")

    if trainable_not_in_opt:
        print("\n[!] Trainable but NOT in optimizer (TOP):")
        for n, sh in trainable_not_in_opt[:max_show]:
            print("  ", n, sh)

    if frozen_in_opt:
        print("\n[!] Frozen but IN optimizer (TOP):")
        for n, sh in frozen_in_opt[:max_show]:
            print("  ", n, sh)

    print("\n[OK] Will update (TOP):")
    for n, sh in will_update[:max_show]:
        print("  ", n, sh)

    return will_update, trainable_not_in_opt, frozen_in_opt
def debug_grads(model, keyword=None, max_show=50):
    got = []
    none = []
    zero = []
    for n,p in model.named_parameters():
        if keyword and keyword not in n:
            continue
        if not p.requires_grad:
            continue
        if p.grad is None:
            none.append(n)
        else:
            s = p.grad.abs().sum().item()
            if s == 0:
                zero.append(n)
            else:
                got.append((n, s))
    print("grad nonzero:", len(got), "grad None:", len(none), "grad zero:", len(zero))
    print("top grad sums:", sorted(got, key=lambda x: -x[1])[:max_show])
    if none: print("grad None top:", none[:max_show])

class HIDRA(Sequential):
    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)

    def start_task(self, task):
        self.current_task = task
        self.scaler = amp1.GradScaler()
        self.summary_writer = SummaryWriter(log_dir=self.experiment_dir+'/tblog/'+str(task))
    
   
    def observe(self, data, center, query_sum, query_count, text=False, epoch=0):
        """
        How the algorithm learns on each data point.
        Freeze all old-task parameters after optimizer step:
        - old LoRA pool slices: [:cur_task_id]
        - old router task-specific params: index < cur_task_id
        """
        data = self.map_tensor_to_device(data)

        if text is True:
            with amp1.autocast(dtype=torch.float16):
                text_encoded = self.policy.compute_loss(
                    data, center, query_sum, query_count, text=True
                )
                return text_encoded

        # -----------------------------
        # helper functions
        # -----------------------------
        def _is_pool_param(name: str) -> bool:
            return (
                "A_pool" in name or "B_pool" in name or
                "A_q_pool" in name or "B_q_pool" in name or
                "A_v_pool" in name or "B_v_pool" in name
            )

        def _get_router_task_index(name: str):
            prefixes = [
                "moe_router.task_embeddings.",
                "moe_router.text_embeddings.",
                "moe_router.task_mul_projs.",
                "moe_router.text_mul_projs.",
                "moe_router.fusion_mlps.",
            ]
            for prefix in prefixes:
                if prefix in name:
                    try:
                        return int(name.split(prefix)[1].split(".")[0])
                    except Exception:
                        return None
            return None

        def _infer_current_task_id() -> int:
            """
            Infer current task id from router task_embeddings length.
            Assumption:
            task0 -> len = 1 -> cur_task_id = 0
            task1 -> len = 2 -> cur_task_id = 1
            ...
            """
            try:
                return len(self.policy.moe_router.task_embeddings) - 1
            except Exception:
                return 0

        cur_task_id = _infer_current_task_id()

        self.optimizer.zero_grad()

        with amp1.autocast(dtype=torch.float16):
            bc_loss, inter_loss, query_in, intra_loss, query_sum, query_count, text_encoded = \
                self.policy.compute_loss(data, center, query_sum, query_count, text)

        loss = bc_loss + self.cfg.train.intra * intra_loss + self.cfg.train.inter * inter_loss

        # backward
        self.scaler.scale(self.loss_scale * loss).backward()

        # optional grad clip
        if self.cfg.train.grad_clip is not None:
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.cfg.train.grad_clip
            )

        before_old_params = {}

        if cur_task_id > 0:
            for name, p in self.policy.named_parameters():
                # 1) LoRA pool params: save whole tensor, later restore [:cur_task_id]
                if _is_pool_param(name):
                    if p.ndim >= 1 and p.shape[0] > cur_task_id:
                        before_old_params[name] = p.detach().clone()

                # 2) Router task-specific params: save old-task entries only
                else:
                    idx = _get_router_task_index(name)
                    if idx is not None and idx < cur_task_id:
                        before_old_params[name] = p.detach().clone()

        # optimizer step
        self.scaler.step(self.optimizer)
        self.scaler.update()

        # -------------------------------------------------
        # restore OLD-task parameters after optimizer step
        # -------------------------------------------------
        if cur_task_id > 0 and len(before_old_params) > 0:
            with torch.no_grad():
                for name, p in self.policy.named_parameters():
                    if name not in before_old_params:
                        continue

                    old_tensor = before_old_params[name].to(device=p.device, dtype=p.dtype)

                    # restore old slices for LoRA pool params
                    if _is_pool_param(name):
                        # old tasks are [0, cur_task_id-1]
                        # current task is cur_task_id
                        # so restore [:cur_task_id]
                        p.data[:cur_task_id].copy_(old_tensor[:cur_task_id])

                    # restore old router task-specific params
                    else:
                        idx = _get_router_task_index(name)
                        if idx is not None and idx < cur_task_id:
                            p.data.copy_(old_tensor)

        return bc_loss.item(), inter_loss.item(), query_in, intra_loss.item(), query_sum, query_count
    def eval_observe(self, data):
        data = self.map_tensor_to_device(data)
        with torch.no_grad():
            with amp1.autocast(dtype=torch.float16):
                bc_loss, inter_loss, query_in, intra_loss = self.policy.compute_loss(data)
        return bc_loss.item(), inter_loss.item(), query_in, intra_loss
    
    def save_attn_observe(self, data):
        data = self.map_tensor_to_device(data)
        with torch.no_grad():
            with amp1.autocast(dtype=torch.float16):
                data = self.policy.preprocess_input(data, train_mode=True, augmentation=False)
                _, moe_query_in, text_encoded = self.policy.context_encode(data)
                topk_idx, topk_attn_norm= self.policy.infer_lora(moe_query_in, text_encoded, mode='save_attn')
        return moe_query_in, topk_idx, topk_attn_norm
    
    def learn_one_task(self, dataset, task_id, benchmark, result_summary):

        self.start_task(task_id)

        center = torch.zeros(1545, device='cuda', requires_grad=False)
        query_sum = torch.zeros(1545, device='cuda', requires_grad=False)
        query_count = 0

        # recover the corresponding manipulation task ids
        gsz = self.cfg.data.task_group_size
        manip_task_ids = list(range(task_id * gsz, (task_id + 1) * gsz))

        model_checkpoint_name = os.path.join(
            self.experiment_dir, f"task{task_id}_model.pth"
        )
        multiprocessing.set_start_method("fork", force=True)
        if self.cfg.use_ddp:
            torch.distributed.barrier()
            train_dataloader = DataLoader(
                    dataset,
                    batch_size=self.cfg.train.batch_size,
                    num_workers=self.cfg.train.num_workers,
                    shuffle=False,
                    sampler=DistributedSampler(dataset),
                    persistent_workers=True,
            )
        else:
            train_dataloader = DataLoader(
                    dataset,
                    batch_size=self.cfg.train.batch_size,
                    num_workers=self.cfg.train.num_workers,
                    sampler=RandomSampler(dataset),
                    persistent_workers=True,
                )

        if not self.cfg.use_ddp or int(os.environ["RANK"]) == 0:
            successes = []
            training_losses = []
            epochs = []
            peak_memories = []
            
            # for evaluate how fast the agent learns on current task, this corresponds
            # to the area under success rate curve on the new task.
            cumulated_counter = 0.0
            idx_at_best_succ = 0

            prev_success_rate = -1.0
            # best_state_dict = self.policy.state_dict()  # currently save the best model

        task = benchmark.get_task(task_id)
        task_emb = benchmark.get_task_emb(task_id)

        for (idx, data) in enumerate(train_dataloader):
            text = self.observe(data, center, query_sum, query_count, text=True)
            break
        text = text[0]
        self.policy.add_new_and_freeze_previous(self.cfg.policy.ll_expert_per_task, text)#####revising
        
        self.optimizer = eval(self.cfg.train.optimizer.name)(
                    self.policy.parameters(),
                    **self.cfg.train.optimizer.kwargs,
                )

        self.scheduler = None
        try:
            if self.cfg.train.scheduler is not None:
                self.router_lr_scale = self.cfg.policy.router_lr_scale
                self.base_lr = self.cfg.train.optimizer.kwargs['lr']
                self.cfg.train.scheduler.kwargs['max_lr'] = [self.router_lr_scale * self.base_lr, self.base_lr]
                self.cfg.train.scheduler.kwargs['epochs'] = self.cfg.train.n_epochs
                router_list = []
                other_list = []
                head_list = []

                for tensor_name, tensor in self.policy.named_parameters():
                    if 'text_embeddings' in tensor_name:
                        head_list.append(tensor)

                    elif "moe_router" in tensor_name:
                        router_list.append(tensor)

                    else:
                        other_list.append(tensor)
                self.optimizer = eval(self.cfg.train.optimizer.name)(
                    [{'params': router_list, 'lr': self.router_lr_scale * self.base_lr}, 
                    {'params': other_list},
                    {'params': head_list, 'lr': 0.001 * self.base_lr}],
                    **self.cfg.train.optimizer.kwargs
                )
        except:
            pass    

        # start training
        for epoch in range(0, self.cfg.train.n_epochs):
        # for epoch in range(0,  1):

            t0 = time.time()

            if self.cfg.use_ddp:
                train_dataloader.sampler.set_epoch(epoch)

            self.policy.train()
            training_loss_avg = 0.0
            inter_loss_avg = 0.0
            intra_loss_avg = 0.0

            for (idx, data) in enumerate(train_dataloader):
                loss, inter_loss, query_in, intra_loss,query_sum, query_count = self.observe(data, center, query_sum, query_count,epoch)
                training_loss_avg += loss
                inter_loss_avg += inter_loss
                intra_loss_avg += intra_loss
                if self.scheduler is not None:
                    self.scheduler.step() 

            t1 = time.time()

            if torch.cuda.is_available():
                MB = 1024.0 * 1024.0
                peak_memory = (torch.cuda.max_memory_allocated() / MB) / 1000 
            else:
                peak_memory = 0

            if self.cfg.use_ddp:
                training_loss_avg = torch.as_tensor(training_loss_avg, device=torch.device("cuda:"+os.environ["RANK"]))
                peak_memory = torch.as_tensor(peak_memory, device=torch.device("cuda:"+os.environ["RANK"]))
                dataloader_len = torch.as_tensor(len(train_dataloader), device=torch.device("cuda:"+os.environ["RANK"]))
                
                training_loss_gather_list = [torch.zeros_like(training_loss_avg) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None
                peak_memory_gather_list = [torch.zeros_like(peak_memory) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None
                dataloader_len_gather_list = [torch.zeros_like(dataloader_len) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None

                dist.gather(training_loss_avg, training_loss_gather_list, dst=0)
                dist.gather(peak_memory, peak_memory_gather_list, dst=0)
                dist.gather(dataloader_len, dataloader_len_gather_list, dst=0)
                
                if int(os.environ["RANK"]) == 0:
                    training_loss = sum(training_loss_gather_list).item() / sum(dataloader_len_gather_list).item()
                    peak_memory = sum(peak_memory_gather_list).item()
                    print(
                        f'[info] # Batch: {sum(dataloader_len_gather_list).item()} | Epoch: {epoch:3d} | '
                        f'train loss: {training_loss:5.2f} | '
                        f'time: {(t1-t0)/60:4.2f} | Memory utilization: %.3f GB' % peak_memory
                    )
            else:
                training_loss_avg /= len(train_dataloader)
                inter_loss_avg /= len(train_dataloader)
                intra_loss_avg /= len(train_dataloader)
                print(
                    f'[info] # Batch: {len(train_dataloader)} | Epoch: {epoch:3d} | '
                    f'train loss: {training_loss_avg:5.2f} | '
                    f'inter loss: {inter_loss_avg:5.2f} | '
                    f'intra loss: {intra_loss_avg:5.2f} | '
                    f'time: {(t1-t0)/60:4.2f} | Memory utilization: %.3f GB' % peak_memory
                )
            
            if (not self.cfg.use_ddp) or (int(os.environ["RANK"]) == 0):
                self.summary_writer.add_scalar("bc/train_loss", training_loss_avg, epoch)
                self.summary_writer.add_scalar("bc/peak_memory", peak_memory, epoch)
                
            if  epoch != -1 and (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0) and (not self.cfg.debug_no_eval):  # evaluate BC loss

                torch_save_model(self.policy, os.path.join(self.experiment_dir, "task{}_epoch{}_model.pth".format(task_id,epoch)), cfg=self.cfg, learnable_only=True)
                torch_save_model(self.policy.moe_router, os.path.join(self.experiment_dir, "task{}_epoch{}_moe_router.pth".format(task_id,epoch)), cfg=self.cfg)
                
                t0 = time.time()

                task_str = f"k{task_id}_e{epoch//self.cfg.eval.eval_every}"
                sim_states = (
                    result_summary[task_str] if self.cfg.eval.save_sim_states else None
                )
                
                success_rate = evaluate_one_task_success(
                    cfg=self.cfg,
                    algo=self,
                    task=task,
                    task_emb=task_emb,
                    task_id=task_id,
                    sim_states=sim_states,
                    task_str="",
                )
                
                epochs.append(epoch)
                peak_memories.append(peak_memory)
                training_losses.append(training_loss_avg)
                successes.append(success_rate)
                
                self.summary_writer.add_scalar("success_rate", success_rate, epoch)

                if prev_success_rate < success_rate:
                    torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=True)
                    prev_success_rate = success_rate
                    idx_at_best_succ = len(training_losses) - 1

                    cumulated_counter += 1.0
                    ci = confidence_interval(success_rate, self.cfg.eval.n_eval)
                    tmp_successes = np.array(successes)
                    tmp_successes[idx_at_best_succ:] = successes[idx_at_best_succ]
                
                msg = (
                    f"[info] Epoch: {epoch:3d} | succ: {success_rate:4.2f} ± {ci:4.2f} "
                    f"| best succ: {prev_success_rate} "
                    f"| succ. AoC {tmp_successes.sum()/cumulated_counter:4.2f} "
                    f"| time: {(t1-t0)/60:4.2f}"
                )

                print(msg, flush=True)

                with open(os.path.join(self.cfg.experiment_dir, "{}.txt".format(benchmark.name)), "a") as f:
                    f.write(msg + "\n")

            if self.cfg.use_ddp:
                torch.distributed.barrier()
        
        # load the best performance agent on the current task
        if epoch > -1 and (not self.cfg.debug_no_eval):
            msg = self.policy.load_state_dict(torch_load_model(model_checkpoint_name)[0], strict=False)
            print(f'[info] {msg}')

        torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=True)
        
        if (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0) and (not self.cfg.debug_no_eval) and epoch == self.cfg.train.n_epochs:
            # return the metrics regarding forward transfer
            training_losses = np.array(training_losses)
            successes = np.array(successes)
            epochs = np.array(epochs)
            peak_memories = np.array(peak_memories)
            auc_checkpoint_name = os.path.join(
                self.experiment_dir, f"task{task_id}_auc.log"
            )
            torch.save(
                {   "epochs": epochs,
                    "success": successes,
                    "training_loss": training_losses,
                    "peak_memories": peak_memories,
                },
                auc_checkpoint_name,
            )

            # pretend that the agent stops learning once it reaches the peak performance

            training_losses[idx_at_best_succ:] = training_losses[idx_at_best_succ]
            successes[idx_at_best_succ:] = successes[idx_at_best_succ]
            return successes.sum() / cumulated_counter, training_losses.sum() / cumulated_counter
        else:
            return 0.0, 0.0
