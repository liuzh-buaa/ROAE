import copy
import cProfile
import datetime
import json
import os
import pdb
import pstats
import random
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Literal

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
import tyro
from rich.pretty import pprint
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from algorithms.hetgat import HetGAT
from algorithms.psmdrl import PSMDRLModel
from algorithms.request_transformer import RequestTransformer
from algorithms.ensemble_qrdqn_hetgat_daet import EnsembleQRDQNHetGAT
from joars_env import JOARSEnv
from utils import (dict_to_batch_tensor, get_index_dict, load_layout,
                   preprocess_shortest_paths, stack_nested_dicts)


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[: -len(".py")]
    """the name of this experiment"""
    seed: int = 1
    """seed of the experiment"""
    torch_deterministic: bool = True
    """if toggled, `torch.backends.cudnn.deterministic=False`"""
    cuda: bool = True
    """if toggled, cuda will be enabled by default"""

    # Algorithm specific arguments
    # num_iterations = total_timesteps // (local_num_envs * world_size) // num_steps
    # 1500 = 1536000 // (4 * 2) // 128 = 1500
    total_timesteps: int = 1536000
    """total timesteps of the experiments"""
    learning_rate: float = 5e-5
    """the learning rate of the optimizer"""
    local_num_envs: int = 8
    """the number of parallel game environments (in the local rank)"""
    num_steps: int = 128
    """the number of steps to run in each environment per policy rollout"""
    anneal_lr: bool = True
    """Toggle learning rate annealing for policy and value networks"""
    gamma: float = 0.999
    """the discount factor gamma"""
    gae_lambda: float = 0.95
    """the lambda for the general advantage estimation"""
    num_minibatches: int = 4
    """the number of mini-batches"""
    update_epochs: int = 4
    """the K epochs to update the policy"""
    norm_adv: bool = True
    """Toggles advantages normalization"""
    clip_coef: float = 0.1
    """the surrogate clipping coefficient"""
    clip_vloss: bool = True
    """Toggles whether or not to use a clipped loss for the value function, as per the paper."""
    ent_coef: float = 0.01
    """coefficient of the entropy"""
    vf_coef: float = 0.1
    """coefficient of the value function"""
    max_grad_norm: float = 0.5
    """the maximum norm for the gradient clipping"""
    target_kl: float = 0.01
    """the target KL divergence threshold"""
    device_ids: List[int] = field(default_factory=lambda: [])
    """the device ids that subprocess workers will use"""
    backend: Literal["gloo", "nccl", "mpi"] = "nccl"
    """the backend for distributed training"""

    profiler: bool = False
    """profiler"""

    dataset_type: Literal["real", "syn", "real_daily"] = "real"
    order_num_l: int = 200
    order_num_r: int = 200
    """dataset"""

    env: Literal["joars"] = "joars"  # 基本为默认值
    disable_env_info: bool = False
    train_start_date: str = "0417"  # 基本为默认值
    train_end_date: str = "0513"  # 基本为默认值
    seed_l: int = 100  # 基本为默认值
    seed_r: int = 1000 + 800000 - 1  # 基本为默认值
    reward_factor: float = 1000  # 基本为默认值
    max_len: int = 610  # 基本为默认值
    n_robots: int = None
    filter_k: int = 50
    C_shelf: int = 5
    C_sku: int = 2
    soft_allocate: bool = False
    n_cand: int = 10
    p: float = 5
    gap: int = 300
    batch_allocate: bool = False
    allocate_batch_size: int = 5
    solver_time_limit: float = 10.0
    soft_limit: int = 50
    """env"""

    model: Literal["hetgat", "req", "psmdrl", "ensemble_qrdqn"] = "hetgat"
    layout: str = "geekplus"
    """config"""

    # --- Ensemble QR-DQN + DAET-Mask args (only used when --model ensemble_qrdqn) ---
    num_heads: int = 5
    """number of ensemble heads (K)"""
    num_quantiles: int = 32
    """number of quantile atoms per head (N)"""
    tau_ep: float = 0.1
    """epistemic CV threshold for DAET Gate 2"""
    daet_delta: float = 0.5
    """Q-value margin for DAET Gate 2 heuristic"""
    epsilon_w: float = 0.3
    """Wasserstein ROPE radius for DAET Gate 3"""
    daet_alpha: float = 0.95
    """credibility level for upper credible bound test"""
    use_daet: bool = False
    """apply DAET-Mask pruning during training"""
    prune_starts: int = 1000
    """apply DAET-Mask pruning after prune_starts iterations"""

    # --- EC-ROAA-Mask args (mutually exclusive with --use_daet) ---
    use_ec_roaa: bool = False
    """apply EC-ROAA soft mask during training (mutually exclusive with --use_daet)"""
    cvar_alpha: float = 0.1
    """CVaR tail fraction for EC-ROAA"""
    epsilon_rho: float = 1.0
    """CVaR ROPE radius for EC-ROAA equivalence test"""
    reference_lcb_beta: float = 1.0
    """LCB conservatism coefficient for EC-ROAA reference selection"""
    ensemble_quantile_q: float = 1.0
    """quantile of discrepancy distribution for EC-ROAA"""
    eta: float = 0.05
    """soft mask suppression factor for EC-ROAA"""

    # --- CVaR actor objective ---
    cvar_actor: bool = False
    """use CVaR-reweighted PPO surrogate for the actor loss"""
    cvar_actor_alpha: float = 0.1
    """CVaR tail fraction for the actor objective (e.g. 0.1 = worst 10%)"""

    # --- QR-DQN auxiliary loss ---
    qr_loss_coef: float = 1.0
    """coefficient for the auxiliary QR-DQN distributional loss"""
    quantile_huber_kappa: float = 1.0
    """Huber loss threshold κ for the quantile regression loss"""

    only_eval: bool = False
    eval_start_date: str = "0513"  # 基本为默认值
    eval_end_date: str = "0518"  # 基本为默认值
    eval_seed_l: int = 0
    eval_seed_r: int = 99
    eval_num_envs: int = 5
    checkpoint_path: str = None
    """evaluate config"""

    evaluation_interval: int = 1
    valid_start_date: str = "0513"  # 基本为默认值
    valid_end_date: str = "0518"  # 基本为默认值
    valid_seed_l: int = 0
    valid_seed_r: int = 99
    valid_num_envs: int = 5
    print_all: bool = False
    opt_obj: Literal["distance", "makespan"] = "makespan"  # 基本为默认值
    """validate config"""

    embed_dim: int = 256
    nhead: int = 4
    num_layers: int = 3
    torch_compile: bool = False
    """model config"""

    cpu: bool = False
    norm: bool = True # 基本为默认值
    """train config"""

    # to be filled in runtime
    local_batch_size: int = 0
    """the local batch size in the local rank (computed in runtime)"""
    local_minibatch_size: int = 0
    """the local mini-batch size in the local rank (computed in runtime)"""
    num_envs: int = 0
    """the number of parallel game environments (computed in runtime)"""
    batch_size: int = 0
    """the batch size (computed in runtime)"""
    minibatch_size: int = 0
    """the mini-batch size (computed in runtime)"""
    num_iterations: int = 0
    """the number of iterations (computed in runtime)"""
    world_size: int = 0
    """the number of processes (computed in runtime)"""


def make_env(env_config):
    def thunk():
        env = JOARSEnv(env_config)
        return env
    return thunk


if __name__ == "__main__":
    # taken from https://pytorch.org/docs/stable/elastic/run.html
    args = tyro.cli(Args)
    if args.cvar_actor and not (0.0 < args.cvar_actor_alpha <= 1.0):
        raise ValueError("--cvar_actor_alpha must be in (0, 1].")
    if args.use_daet and args.use_ec_roaa:
        raise ValueError("--use_daet and --use_ec_roaa are mutually exclusive")
    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    args.world_size = int(os.getenv("WORLD_SIZE", "1"))
    args.local_batch_size = int(args.local_num_envs * args.num_steps)
    args.local_minibatch_size = int(args.local_batch_size // args.num_minibatches)
    args.num_envs = args.local_num_envs * args.world_size
    args.batch_size = int(args.num_envs * args.num_steps)
    args.minibatch_size = int(args.batch_size // args.num_minibatches)
    args.num_iterations = args.total_timesteps // args.batch_size

    if args.profiler:
        profiler = cProfile.Profile()
        profiler.enable()

    if args.world_size > 1:
        dist.init_process_group(
            args.backend, rank=local_rank, world_size=args.world_size, timeout=datetime.timedelta(seconds=18000)
        )
    else:
        warnings.warn("Not using distributed mode!")

    time_str = datetime.datetime.now().strftime("%m%d-%H%M%S")
    exp_name = f"{time_str}-{args.model}"
    run_name = exp_name

    writer = None
    if local_rank == 0:
        writer = SummaryWriter(f"runs/{run_name}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
        )
        pprint(args)
        args_path = os.path.join(f"runs/{run_name}", "args.json")
        with open(args_path, "w") as f:
            json.dump(vars(args), f, indent=2, default=str)

    # TRY NOT TO MODIFY: seeding
    # CRUCIAL: note that we needed to pass a different seed for each data parallelism worker
    args.seed += local_rank
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed - local_rank)
    torch.backends.cudnn.deterministic = args.torch_deterministic

    seed_len = (args.seed_r - args.seed_l + 1) // args.world_size
    args.seed_r = args.seed_l + (local_rank + 1) * seed_len - 1
    args.seed_l = args.seed_l + local_rank * seed_len
    num_eval_instances = args.eval_seed_r - args.eval_seed_l + 1
    num_valid_instances = args.valid_seed_r - args.valid_seed_l + 1
    assert (args.valid_seed_r - args.valid_seed_l + 1) % args.world_size == 0
    valid_seed_len = (args.valid_seed_r - args.valid_seed_l + 1) // args.world_size
    args.valid_seed_r = args.valid_seed_l + (local_rank + 1) * valid_seed_len - 1
    args.valid_seed_l = args.valid_seed_l + local_rank * valid_seed_len

    if args.cpu:
        device = torch.device("cpu")
    elif len(args.device_ids) > 0:
        assert (
            len(args.device_ids) == args.world_size
        ), "you must specify the same number of device ids as `--nproc_per_node`"
        device = torch.device(
            f"cuda:{args.device_ids[local_rank]}" if torch.cuda.is_available() and args.cuda else "cpu"
        )
    else:
        device_count = torch.cuda.device_count()
        if device_count < args.world_size:
            device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
        else:
            device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() and args.cuda else "cpu")

    os.makedirs(f"output/checkpoints", exist_ok=True)
    os.makedirs(f"output/plots", exist_ok=True)

    # --- History accumulators for end-of-training plots ---
    hist_iterations = []        # iteration index
    hist_eval_makespan = []     # evaluation makespan
    hist_eval_completed = []    # evaluation completed time
    hist_eval_distance = []     # evaluation distance
    hist_eval_hit_count = []    # evaluation hit count
    hist_u_ep_mean = []         # epistemic uncertainty mean
    hist_u_ep_p90 = []          # epistemic uncertainty p90
    hist_u_ep_max = []          # epistemic uncertainty max
    hist_w1_mean = []           # W1 distance mean
    hist_w1_max = []            # W1 distance max
    hist_mask_rate = []         # DAET mask rate
    hist_ec_roaa_mask_rate = [] # EC-ROAA soft mask rate
    hist_cvar_disc_mean = []    # CVaR discrepancy mean
    hist_u_ep_cvar_mean = []    # epistemic uncertainty on CVaR
    hist_u_iterations = []      # iteration index for uncertainty

    layout = load_layout(args.layout)
    distance_matrix = preprocess_shortest_paths(layout, args.layout)

    base_env_config = {
        "print_env_info": not args.disable_env_info,
        "seed_l": None,
        "seed_r": None,
        'layout': args.layout,
        'reward_factor': args.reward_factor,
        'max_len': args.max_len,
        'distance_matrix': distance_matrix,
        'dataset_type': args.dataset_type,
        'start_date': None,
        'end_date': None,
        'order_num_l': args.order_num_l,
        'order_num_r': args.order_num_r,
        'n_robots': args.n_robots,
        'C_shelf': args.C_shelf,
        'C_sku': args.C_sku,
        "use_norm": args.norm,
        'filter_k': args.filter_k,
        'soft_allocate': args.soft_allocate,
        'n_cand': args.n_cand,
        'p': args.p,
        'gap': args.gap,
        'batch_allocate': args.batch_allocate,
        'batch_size': args.allocate_batch_size, # 映射为环境所需的 batch_size
        'solver_time_limit': args.solver_time_limit,
        'soft_limit': args.soft_limit,
    }

    train_env_config = base_env_config.copy()
    train_env_config["stage"] = "train"
    train_env_config["start_date"] = args.train_start_date
    train_env_config["end_date"] = args.train_end_date
    train_env_configs = [None] * args.local_num_envs

    valid_env_config = base_env_config.copy()
    valid_env_config["stage"] = "validate"
    valid_env_config["start_date"] = args.valid_start_date
    valid_env_config["end_date"] = args.valid_end_date
    valid_env_config["reward_factor"] = 1
    valid_num_envs = args.valid_num_envs
    valid_env_configs = [None] * valid_num_envs

    # env setup
    train_envs_list = []
    T = (args.seed_r - args.seed_l + 1) // args.local_num_envs
    for i in range(args.local_num_envs):
        train_env_configs[i] = train_env_config.copy()
        train_env_configs[i]["seed_l"] = args.seed_l + i * T
        train_env_configs[i]["seed_r"] = args.seed_l + (i + 1) * T
        train_envs_list.append(make_env(train_env_configs[i]))
    train_envs = gym.vector.SyncVectorEnv(train_envs_list)

    assert (args.valid_seed_r - args.valid_seed_l + 1) % valid_num_envs == 0, f"{(args.valid_seed_r - args.valid_seed_l + 1)}, {valid_num_envs}"
    T = (args.valid_seed_r - args.valid_seed_l + 1) // valid_num_envs
    instance_per_env = T
    valid_envs_list = []
    for i in range(valid_num_envs):
        valid_env_configs[i] = valid_env_config.copy()
        valid_env_configs[i]["seed_l"] = args.valid_seed_l + i * T
        valid_env_configs[i]["seed_r"] = args.valid_seed_l + (i + 1) * T
        valid_envs_list.append(make_env(valid_env_configs[i]))
    valid_envs = gym.vector.SyncVectorEnv(valid_envs_list)

    if args.model == "psmdrl":
        Agent = PSMDRLModel
        model_config = {
            "embed_dim": args.embed_dim,
            "n_heads": args.nhead,
            "n_layers": args.num_layers,
            "layout": args.layout,
            "distance_matrix": distance_matrix,
            "device": device,
            "n_robots": args.n_robots,
        }
    elif args.model == "hetgat":
        Agent = HetGAT
        model_config = {
            "embed_dim": args.embed_dim,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "layout": args.layout,
            "distance_matrix": distance_matrix,
            "device": device,
            "n_robots": args.n_robots,
            'soft_allocate': args.soft_allocate,
        }
    elif args.model == "ensemble_qrdqn":
        Agent = EnsembleQRDQNHetGAT
        model_config = {
            "embed_dim": args.embed_dim,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "layout": args.layout,
            "distance_matrix": distance_matrix,
            "device": device,
            "n_robots": args.n_robots,
            "soft_allocate": args.soft_allocate,
            # Ensemble + Distributional RL
            "num_heads": args.num_heads,
            "num_quantiles": args.num_quantiles,
            # DAET-Mask gating
            "tau_ep": args.tau_ep,
            "delta": args.daet_delta,
            "epsilon_w": args.epsilon_w,
            "alpha": args.daet_alpha,
            "prune_starts": args.prune_starts,
            # EC-ROAA-Mask gating
            "cvar_alpha": args.cvar_alpha,
            "epsilon_rho": args.epsilon_rho,
            "reference_lcb_beta": args.reference_lcb_beta,
            "ensemble_quantile_q": args.ensemble_quantile_q,
            "eta": args.eta,
        }
    else:
        Agent = RequestTransformer
        model_config = {
            "embed_dim": args.embed_dim,
            "nhead": args.nhead,
            "num_layers": args.num_layers,
            "layout": args.layout,
            "distance_matrix": distance_matrix,
            "device": device,
            "n_robots": args.n_robots,
            'soft_allocate': args.soft_allocate,
        }

    if args.only_eval:
        assert args.checkpoint_path is not None
        eval_env_config = base_env_config.copy()
        eval_env_config["stage"] = "evaluate"
        eval_env_config["start_date"] = args.eval_start_date
        eval_env_config["end_date"] = args.eval_end_date
        eval_env_config["p"] = None
        eval_env_config["reward_factor"] = 1
        eval_num_envs = args.eval_num_envs
        eval_env_configs = [None] * eval_num_envs

        assert (args.eval_seed_r - args.eval_seed_l + 1) % args.world_size == 0
        eval_seed_len = (args.eval_seed_r - args.eval_seed_l + 1) // args.world_size
        args.eval_seed_r = args.eval_seed_l + (local_rank + 1) * eval_seed_len - 1
        args.eval_seed_l = args.eval_seed_l + local_rank * eval_seed_len

        assert (args.eval_seed_r - args.eval_seed_l + 1) % eval_num_envs == 0
        T = (args.eval_seed_r - args.eval_seed_l + 1) // eval_num_envs
        instance_per_env = T
        eval_envs_list = []
        for i in range(eval_num_envs):
            eval_env_configs[i] = eval_env_config.copy()
            eval_env_configs[i]["seed_l"] = args.eval_seed_l + i * T
            eval_env_configs[i]["seed_r"] = args.eval_seed_l + (i + 1) * T
            eval_envs_list.append(make_env(eval_env_configs[i]))
        eval_envs = gym.vector.SyncVectorEnv(eval_envs_list)
        loaded_checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
        model_config = loaded_checkpoint["model_config"]
        model_config["device"] = device
        agent = Agent(model_config)
        if args.torch_compile:
            agent = torch.compile(agent)
        agent.load_state_dict(loaded_checkpoint["model_state_dict"])
        agent.to(device)
        agent.eval()
        agent.training = False

        distances = []
        makespans = []
        completed_times = []
        hit_counts = []
        avg_candidates_sizes = []
        inference_time = 0

        with torch.no_grad():
            for seed in tqdm(
                range((args.eval_seed_r - args.eval_seed_l + 1) // eval_num_envs), desc=f"local rank {local_rank}"
            ):
                tmp_next_obs, _ = eval_envs.reset(
                    seed=[args.eval_seed_l + seed + instance_per_env * i for i in range(eval_num_envs)],
                    options="reset_obs",
                )
                tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                tmp_done = False

                while not tmp_done:
                    inference_time -= time.time()
                    logits = agent.get_logits(tmp_next_obs)
                    # Optionally apply DAET-Mask pruning during evaluation
                    if args.use_daet and hasattr(agent, 'compute_daet_mask'):
                        daet_mask = agent.compute_daet_mask(tmp_next_obs)
                        logits = logits.masked_fill(~daet_mask, float('-inf'))
                    elif args.use_ec_roaa and hasattr(agent, 'compute_ec_roaa_mask'):
                        soft_mask = agent.compute_ec_roaa_mask(tmp_next_obs)
                        logits = logits + torch.log(soft_mask.clamp(min=1e-8))
                    inference_time += time.time()
                    tmp_action = logits.argmax(dim=-1)
                    tmp_next_obs, tmp_reward, tmp_terminations, tmp_truncations, tmp_infos = eval_envs.step(
                        tmp_action.cpu().numpy()
                    )
                    tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                    tmp_done = tmp_terminations.all()

                for i in range(eval_num_envs):
                    distances.append(tmp_infos["final_info"][i]["distance"])
                    makespans.append(tmp_infos["final_info"][i]["makespan"])
                    completed_times.append(tmp_infos["final_info"][i]["orders_completed_time"])
                    hit_counts.append(tmp_infos["final_info"][i]["hit_count"])
                    avg_candidates_sizes.append(tmp_infos["final_info"][i]["avg_candidates_size"])

        if args.print_all:
            print(f"local rank: {local_rank} range: [{args.eval_seed_l}, {args.eval_seed_r}]")
            print(distances)
            print(makespans)
        mean_distance_tensor = torch.tensor(distances, device=device).to(torch.float64)
        mean_makespan_tensor = torch.tensor(makespans, device=device).to(torch.float64)
        mean_completed_time_tensor = torch.tensor(completed_times, device=device).to(torch.float64)
        mean_hit_count_tensor = torch.tensor(hit_counts, device=device).to(torch.float64)
        mean_avg_candidates_size_tensor = torch.tensor(avg_candidates_sizes, device=device).to(torch.float64)
        total_greedy_allocations_tensor = torch.tensor(
            sum(env.greedy_cnt for env in eval_envs.envs), device=device, dtype=torch.float64
        )
        # print(total_greedy_allocations_tensor)
        if args.world_size > 1:
            dist.all_reduce(mean_distance_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_makespan_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_completed_time_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_hit_count_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_avg_candidates_size_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(total_greedy_allocations_tensor, dist.ReduceOp.SUM)

        if local_rank == 0:
            mean_distance = mean_distance_tensor.sum().item() / num_eval_instances
            print(f"mean distance: {mean_distance}")
            mean_makespan = mean_makespan_tensor.sum().item() / num_eval_instances
            print(f"mean makespan: {mean_makespan}")
            mean_completed_time = mean_completed_time_tensor.sum().item() / num_eval_instances
            print(f"mean completed time: {mean_completed_time}")
            mean_hit_count = mean_hit_count_tensor.sum().item() / num_eval_instances
            print(f"mean hit count: {mean_hit_count}")
            mean_avg_candidates_size = mean_avg_candidates_size_tensor.sum().item() / num_eval_instances
            print(f"mean avg candidates size: {mean_avg_candidates_size}")
            print(f"inference time: {inference_time}")
            print(f"greedy allocations: {int(total_greedy_allocations_tensor.item())}")
        if args.profiler:
            profiler.disable()
            stats = pstats.Stats(profiler).sort_stats("cumtime")
            stats.dump_stats(f"output/{exp_name}_profile.out")
        exit(0)
    else:
        agent = Agent(model_config).to(device)
        if args.torch_compile:
            agent = torch.compile(agent)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    # --- Target network for stable QR-DQN bootstrapping ---
    agent_target = copy.deepcopy(agent)
    agent_target.eval()
    for param in agent_target.parameters():
        param.requires_grad = False

    # --- Resume from checkpoint for continued training ---
    resume_iteration = 0
    _swap_back_to_latest = False
    if not args.only_eval and args.checkpoint_path is not None:
        loaded_ckpt = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
        agent.load_state_dict(loaded_ckpt["model_state_dict"])
        if "target_state_dict" in loaded_ckpt:
            agent_target.load_state_dict(loaded_ckpt["target_state_dict"])
        else:
            # Old checkpoint without target net — init from online net
            agent_target.load_state_dict(loaded_ckpt["model_state_dict"])
        if "optimizer_state_dict" in loaded_ckpt:
            optimizer.load_state_dict(loaded_ckpt["optimizer_state_dict"])
        if "iteration" in loaded_ckpt:
            resume_iteration = loaded_ckpt["iteration"]
        # Determine checkpoint type by filename
        is_latest_checkpoint = "latest" in os.path.basename(args.checkpoint_path)
        # If resuming from latest, temporarily load best model for initial eval
        if is_latest_checkpoint:
            best_ckpt_path = args.checkpoint_path.replace("_latest.pt", ".pt")
            if os.path.exists(best_ckpt_path):
                # Save latest model state for swap-back after initial eval
                _latest_state_dict = copy.deepcopy(agent.state_dict())
                _latest_target_state_dict = copy.deepcopy(agent_target.state_dict())
                # Load best model for initial eval
                best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
                agent.load_state_dict(best_ckpt["model_state_dict"])
                if "target_state_dict" in best_ckpt:
                    agent_target.load_state_dict(best_ckpt["target_state_dict"])
                del best_ckpt
                _swap_back_to_latest = True
                if local_rank == 0:
                    print(f"Loaded best model from {best_ckpt_path} for initial eval (will swap back to latest after)")
        if local_rank == 0:
            ckpt_type = "latest" if is_latest_checkpoint else "best"
            print(f"Resumed from {ckpt_type} checkpoint: {args.checkpoint_path} (iteration {resume_iteration})")

    if args.world_size > 1:
        for param in agent.parameters():
            dist.broadcast(param.data, src=0)
        for param in agent_target.parameters():
            dist.broadcast(param.data, src=0)

    if local_rank == 0:
        # 统计可训练参数
        trainable_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
        # 统计不可训练参数
        non_trainable_params = sum(p.numel() for p in agent.parameters() if not p.requires_grad)
        print(f"可训练参数: {trainable_params:,}")
        print(f"不可训练参数: {non_trainable_params:,}")

    # ALGO Logic: Storage setup
    obs = [None] * args.num_steps
    actions = torch.zeros((args.num_steps, args.local_num_envs) + train_envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    timestamps = torch.zeros((args.num_steps, args.local_num_envs)).to(device)

    # --- CVaR actor: per-step episode/fragment ID ---
    # Each step is assigned an episode_id; all steps in the same
    # episode/fragment share the same return G and CVaR weight.
    episode_ids = torch.zeros((args.num_steps, args.local_num_envs), dtype=torch.long, device=device)

    # --- EC-ROAA soft mask buffer (separate from obs to avoid reference aliasing) ---
    ec_roaa_mask_buffer = [None] * args.num_steps
    # >>> 新增记录每步时间间隔的 buffer <<<
    # SMDP的“时间感知折扣” (Time-Aware Discounting)在你的论文和 PPO 的 GAE 计算中，你处理变长时间间隔的方式是：$\gamma_t = \gamma^{\Delta \tau_t}$（见SOAR论文的 5.2 节 Time-Aware PPO Optimization）。
    # 但在你现在的 compute_qr_loss 中，计算目标分位数时：目前 ensemble_qrdqn_hetgat.py 的 295 行
    # targets = r + gamma * next_q * (1.0 - d)
    # 这里使用的是固定步长的 $\gamma$（默认为 0.999）。这导致了一个严重的理论割裂：你的策略网络（PPO）认为未来的奖励随物理时间指数衰减，而你的价值网络（QR-DQN）却认为未来的奖励随决策步数（Step）恒定衰减。
    # 修复方案：将时间间隔（$\Delta t$）传入 QR Loss为了让整个架构在物理逻辑上 100% 闭环，你需要把每一步消耗的物理时间 dt 也传给 compute_qr_loss。
    dts = torch.zeros((args.num_steps, args.local_num_envs)).to(device)

    # --- QR-DQN auxiliary buffers ---
    # next_obs and termination flags for distributional TD targets.
    next_obs_buffer = [None] * args.num_steps
    transition_dones = torch.zeros((args.num_steps, args.local_num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = resume_iteration * args.num_envs * args.num_steps
    start_time = time.time()
    next_obs, infos = train_envs.reset()
    next_obs = dict_to_batch_tensor(next_obs, torch.float32, device)
    next_done = torch.zeros(args.local_num_envs).to(device)
    next_timestamp = torch.tensor(infos['timestamp']).to(device).view(-1)
    min_distance = 9999999
    min_makespan = 9999999
    min_completed_time = 9999999
    min_hit_count = 9999999
    update_iteration = 0

    # --- CVaR actor: running episode ID per env ---
    cur_episode_id = torch.arange(args.local_num_envs, dtype=torch.long, device=device)
    episode_id_counter = args.local_num_envs

    # for iteration in tqdm(range(1, args.num_iterations + 1)):
    for iteration in range(1 + resume_iteration, args.num_iterations + 1):

        if iteration > args.prune_starts:
            if args.use_daet:
                agent.daet_active = True
            elif args.use_ec_roaa:
                agent.ec_roaa_active = True

        if iteration == 1 + resume_iteration or (iteration - 1) % args.evaluation_interval == 0:
            agent.eval()
            agent.training = False

            distances = []
            makespans = []
            completed_times = []
            hit_counts = []
            valid_rewards = []

            with torch.no_grad():
                for seed in tqdm(
                    range((args.valid_seed_r - args.valid_seed_l + 1) // valid_num_envs),
                    desc=f"local rank {local_rank}",
                ):
                    tmp_next_obs, _ = valid_envs.reset(
                        seed=[args.valid_seed_l + seed + instance_per_env * i for i in range(valid_num_envs)],
                        options="reset_obs",
                    )
                    tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                    tmp_done = False

                    while not tmp_done:
                        logits = agent.get_logits(tmp_next_obs)
                        # Optionally apply DAET-Mask pruning during evaluation
                        if args.use_daet and hasattr(agent, 'compute_daet_mask'):
                            daet_mask = agent.compute_daet_mask(tmp_next_obs)
                            masked_logits = logits.masked_fill(~daet_mask, float('-inf'))
                            # Safety: keep original logits if DAET pruned all
                            has_valid = torch.isfinite(masked_logits).any(dim=1)
                            logits = torch.where(has_valid.unsqueeze(1), masked_logits, logits)
                        elif args.use_ec_roaa and hasattr(agent, 'compute_ec_roaa_mask'):
                            soft_mask = agent.compute_ec_roaa_mask(tmp_next_obs)
                            logits = logits + torch.log(soft_mask.clamp(min=1e-8))
                        tmp_action = logits.argmax(dim=-1)
                        tmp_next_obs, tmp_reward, tmp_terminations, tmp_truncations, tmp_infos = valid_envs.step(
                            tmp_action.cpu().numpy()
                        )
                        tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                        tmp_done = tmp_terminations.all()

                    for i in range(valid_num_envs):
                        distances.append(tmp_infos["final_info"][i]["distance"])
                        makespans.append(tmp_infos["final_info"][i]["makespan"])
                        completed_times.append(tmp_infos["final_info"][i]["orders_completed_time"])
                        valid_rewards.append(tmp_infos["final_info"][i]["reward"])
                        hit_counts.append(tmp_infos["final_info"][i]["hit_count"])
            if args.print_all:
                print(f"local rank: {local_rank} range: [{args.valid_seed_l}, {args.valid_seed_r}]")
                print(distances)
                print(makespans)
            mean_distance_tensor = torch.tensor(distances, device=device).to(torch.float64)
            mean_makespan_tensor = torch.tensor(makespans, device=device).to(torch.float64)
            mean_completed_time_tensor = torch.tensor(completed_times, device=device).to(torch.float64)
            mean_valid_reward_tensor = torch.tensor(valid_rewards, device=device).to(torch.float64)
            mean_hit_count_tensor = torch.tensor(hit_counts, device=device).to(torch.float64)
            if args.world_size > 1:
                dist.all_reduce(mean_distance_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_makespan_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_completed_time_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_valid_reward_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_hit_count_tensor, dist.ReduceOp.SUM)
            if local_rank == 0:
                print(f"Evaluation: {iteration // args.evaluation_interval}")
                mean_distance = mean_distance_tensor.sum().item() / num_valid_instances
                print(f"mean distance: {mean_distance}")
                mean_makespan = mean_makespan_tensor.sum().item() / num_valid_instances
                print(f"mean makespan: {mean_makespan}")
                mean_completed_time = mean_completed_time_tensor.sum().item() / num_valid_instances
                print(f"mean completed time: {mean_completed_time}")
                mean_hit_count = mean_hit_count_tensor.sum().item() / num_valid_instances
                print(f"mean hit count: {mean_hit_count}")
                mean_valid_reward = mean_valid_reward_tensor.sum().item() / num_valid_instances
                print(f"mean valid reward: {mean_valid_reward}")
                writer.add_scalar("experiment/distance", mean_distance, global_step)
                writer.add_scalar("experiment/makespan", mean_makespan, global_step)
                writer.add_scalar("experiment/completed_time", mean_completed_time, global_step)
                writer.add_scalar("experiment/hit_count", mean_hit_count, global_step)
                writer.add_scalar("experiment/valid_reward", mean_valid_reward, global_step)
                # Accumulate for end-of-training plots
                hist_iterations.append(iteration)
                hist_eval_makespan.append(mean_makespan)
                hist_eval_completed.append(mean_completed_time)
                hist_eval_distance.append(mean_distance)
                hist_eval_hit_count.append(mean_hit_count)
                if (mean_distance < min_distance and args.opt_obj == "distance") or\
                    (mean_makespan < min_makespan and args.opt_obj == "makespan"):
                    min_distance = mean_distance
                    min_makespan = mean_makespan
                    min_completed_time = mean_completed_time
                    min_hit_count = mean_hit_count
                    update_iteration = iteration
                    checkpoint = {
                        "model_state_dict": agent.state_dict(),  # 模型参数
                        "target_state_dict": agent_target.state_dict(),  # 目标网络参数
                        "optimizer_state_dict": optimizer.state_dict(),  # 优化器参数
                        "model_config": model_config,
                        "iteration": iteration,
                        "min_distance": min_distance,
                        "min_makespan": min_makespan,
                        "min_completed_time": min_completed_time,
                        "min_hit_count": min_hit_count,
                    }
                    torch.save(checkpoint, f"output/checkpoints/{exp_name}.pt")
                print(
                    f"min distance: {min_distance} min makespan: {min_makespan} min completed time: {min_completed_time} min hit count: {min_hit_count} update iteration: {update_iteration}"
                )
                # --- Save latest checkpoint every 50 iterations ---
                if iteration % 50 == 0:
                    latest_checkpoint = {
                        "model_state_dict": agent.state_dict(),
                        "target_state_dict": agent_target.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "model_config": model_config,
                        "iteration": iteration,
                    }
                    torch.save(latest_checkpoint, f"output/checkpoints/{exp_name}_latest.pt")

        # Swap back to latest model after initial eval of best model
        if _swap_back_to_latest:
            agent.load_state_dict(_latest_state_dict)
            agent_target.load_state_dict(_latest_target_state_dict)
            del _latest_state_dict, _latest_target_state_dict
            _swap_back_to_latest = False
            if local_rank == 0:
                print(f"Swapped back to latest model for continued training")

        agent.train()
        agent.training = True
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs

            # Reset EC-ROAA mask buffer entry for this step
            ec_roaa_mask_buffer[step] = None

            # --- Mask injection: overwrite action_mask BEFORE storing ---
            # This guarantees the same mask is used during both rollout
            # (action=None) and PPO epoch optimisation (action=b_actions),
            # preventing the fatal "mask shift" where parameter drift
            # causes newlogprob to diverge from old_logprob.
            with torch.no_grad():
                if agent.daet_active:
                    daet_mask = agent.compute_daet_mask(next_obs)
                    orig_mask = next_obs["global"]["action_mask"].to(device).bool()
                    final_mask = daet_mask & orig_mask
                    # Safety: if DAET pruned all legal actions, keep original
                    has_valid = final_mask.any(dim=1)
                    safe_mask = torch.where(
                        has_valid.unsqueeze(1), final_mask, orig_mask
                    )
                    next_obs["global"]["action_mask"] = safe_mask.float()
                elif agent.ec_roaa_active:
                    # EC-ROAA: compute soft mask and store in separate buffer.
                    # NOT stored in obs dict to avoid reference aliasing with
                    # next_obs_buffer (Python dicts are mutable references).
                    ec_roaa_mask_buffer[step] = agent.compute_ec_roaa_mask(next_obs)

            obs[step] = next_obs
            dones[step] = next_done
            timestamps[step] = next_timestamp

            # --- CVaR actor: assign episode ID for this step ---
            episode_ids[step] = cur_episode_id.clone()

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(
                    next_obs, ec_roaa_soft_mask=ec_roaa_mask_buffer[step],
                )
                values[step] = value.flatten()

                # Defensive guard: verify sampled action is legal.
                # CUDA's multinomial kernel can very rarely produce
                # incorrect indices when many categories have zero
                # probability.  If detected, fall back to argmax.
                cur_mask = next_obs["global"]["action_mask"].to(device).bool()
                illegal = ~cur_mask.gather(1, action.unsqueeze(1).long()).squeeze(1)
                if illegal.any():
                    logits = agent.get_logits(next_obs)
                    logits = logits.masked_fill(~cur_mask, -1e9)
                    fix_action = logits.argmax(dim=-1)
                    fix_logprob = Categorical(logits=logits).log_prob(fix_action)
                    action = torch.where(illegal, fix_action, action)
                    logprob = torch.where(illegal, fix_logprob, logprob)

            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = train_envs.step(action.cpu().numpy())

            # >>> 新增：计算并存储实际流逝的物理时间 dt <<<
            next_ts_tensor = torch.tensor(infos['timestamp']).to(device).view(-1)
            dts[step] = torch.clamp(next_ts_tensor - timestamps[step], min=0.0)
            next_timestamp = next_ts_tensor  # 更新 next_timestamp

            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)

            # --- CVaR actor: bump episode ID for envs that finished ---
            done_mask = torch.tensor(next_done, device=device).bool()
            if done_mask.any():
                num_done = done_mask.sum().item()
                cur_episode_id[done_mask] = torch.arange(
                    episode_id_counter, episode_id_counter + num_done,
                    dtype=torch.long, device=device,
                )
                episode_id_counter += num_done
            # Store termination flags for QR-DQN bootstrapping (use
            # terminations only, NOT truncations, so truncated episodes
            # still bootstrap through the target quantiles).
            transition_dones[step] = torch.tensor(terminations).to(device).float().view(-1)
            next_obs, next_done = dict_to_batch_tensor(next_obs, torch.float32, device), torch.Tensor(next_done).to(
                device
            )
            # Store next_obs for QR-DQN distributional TD targets.
            next_obs_buffer[step] = next_obs

            if not writer:
                continue

        print(f"local_rank: {local_rank}, iteration: {iteration}/{args.num_iterations}")
        if local_rank == 0:
            print(
                f"distance: {min_distance} makespan: {min_makespan} completed time: {min_completed_time} hit count: {min_hit_count} update iteration: {update_iteration} exp name: {exp_name}"
            )

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                    dt = dts[t]
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                    dt = timestamps[t + 1] - timestamps[t]
                # Clamp dt >= 0 to avoid inf from gamma^(negative) at episode boundaries
                dt = torch.clamp(dt, min=0.0)
                # SMDP GAE
                delta = rewards[t] + torch.pow(args.gamma, dt) * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + torch.pow(args.gamma * args.gae_lambda, dt) * nextnonterminal * lastgaelam
                # MDP GAE
                # delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                # advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values

        # ----------------------------------------------------------------
        # CVaR actor: compute per-step weights from episode/fragment returns
        # ----------------------------------------------------------------
        # Each step belongs to an episode_id. All steps sharing an id get
        # the same return G (sum of rewards within that id's span).  For
        # fragments that are still running at rollout end, G includes a
        # bootstrap value estimate.
        # ----------------------------------------------------------------
        if args.cvar_actor:
            with torch.no_grad():
                flat_ep_ids = episode_ids.reshape(-1)              # (T*E,)
                flat_rewards = rewards.reshape(-1)                  # (T*E,)
                flat_dones = dones.reshape(-1)                      # (T*E,)

                unique_ids = flat_ep_ids.unique()
                # Accumulate return per episode/fragment
                ep_return_map = {}
                for uid in unique_ids:
                    mask_uid = (flat_ep_ids == uid.item())
                    ep_return_map[uid.item()] = flat_rewards[mask_uid].sum().item()

                # Bootstrap incomplete fragments: if the last step of an
                # episode_id is NOT a done, add V(s') as continuation value.
                # For each env, check if the current episode_id's fragment
                # is still running at rollout end (i.e. the last step).
                last_step_ids = episode_ids[-1]           # (E,)
                last_step_dones = dones[-1]                # (E,)  -- done at start of last step
                # Actually, next_done after the last env.step is the real
                # terminal signal.  Use transition_dones for precision.
                # But the simplest: check if the fragment's last step is
                # NOT terminated.  We use the final next_done (already
                # computed above the GAE block).
                bootstrap_values = agent.get_value(next_obs).reshape(-1)  # (E,)
                for env_idx in range(args.local_num_envs):
                    uid = last_step_ids[env_idx].item()
                    # If this env's episode was NOT done at the end of rollout
                    if next_done[env_idx].item() < 0.5:
                        ep_return_map[uid] += bootstrap_values[env_idx].item()

                # Build per-episode/fragment return tensor
                unique_ids_list = unique_ids.tolist()
                ep_returns = torch.tensor(
                    [ep_return_map[uid] for uid in unique_ids_list],
                    device=device, dtype=torch.float32,
                )

                # CVaR weight on unique episode/fragment returns
                # (avoids long episodes being over-counted in quantile)
                nu = torch.quantile(ep_returns.float(), q=args.cvar_actor_alpha)
                raw_w_ep = ((nu - ep_returns).clamp_min(0)
                            / args.cvar_actor_alpha)

                # Fallback: if all weights are zero (all returns above nu),
                # use indicator tail weight: w = 1{G <= nu}
                if raw_w_ep.sum().item() < 1e-8:
                    raw_w_ep = (ep_returns <= nu + 1e-6).float()

                # Normalize at episode level
                raw_w_ep = raw_w_ep / (raw_w_ep.mean() + 1e-8)

                # Map episode-level weights back to per-step
                ep_weight_map = {uid: w.item()
                                 for uid, w in zip(unique_ids_list, raw_w_ep)}
                cvar_weights = torch.zeros_like(flat_rewards)
                for uid, w in ep_weight_map.items():
                    cvar_weights[flat_ep_ids == uid] = w

                # Final step-level normalization for PPO loss scale
                cvar_weights = cvar_weights / (cvar_weights.mean() + 1e-8)
        else:
            cvar_weights = None

        # flatten the batch
        b_obs = stack_nested_dicts(obs)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + train_envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_cvar_weights = cvar_weights  # already flat (T*E,) or None

        # --- EC-ROAA soft mask: flatten buffer for PPO epoch ---
        if any(m is not None for m in ec_roaa_mask_buffer):
            b_ec_roaa_masks = torch.stack(ec_roaa_mask_buffer).reshape(
                -1, ec_roaa_mask_buffer[0].shape[-1])
        else:
            b_ec_roaa_masks = None

        # --- QR-DQN auxiliary: flatten next_obs and transition_dones ---
        b_next_obs = stack_nested_dicts(next_obs_buffer)
        b_rewards = rewards.reshape(-1)
        b_transition_dones = transition_dones.reshape(-1)
        b_dts = dts.reshape(-1)  # >>> 新增 flatten <<<
        use_qr = hasattr(agent, 'compute_qr_loss')

        # Optimizing the policy and value network
        b_inds = np.arange(args.local_batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.local_batch_size, args.local_minibatch_size):
                end = start + args.local_minibatch_size
                mb_inds = b_inds[start:end]

                mb_ec_roaa = b_ec_roaa_masks[mb_inds] if b_ec_roaa_masks is not None else None
                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    get_index_dict(b_obs, mb_inds), b_actions.long()[mb_inds],
                    ec_roaa_soft_mask=mb_ec_roaa,
                )
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()

                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl_local = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

                if args.world_size > 1:
                    t = approx_kl_local.detach()
                    dist.all_reduce(t, op=dist.ReduceOp.AVG)
                    approx_kl_global = t
                else:
                    approx_kl_global = approx_kl_local

                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

                # PPO-compatible CVaR-reweighted surrogate:
                # Weight advantages by episode-level CVaR importance so
                # the policy gradient focuses on worst-alpha-fraction
                # trajectories.  Value loss is NOT reweighted — the critic
                # still estimates E[return] as a variance-reduction baseline.
                if b_cvar_weights is not None:
                    mb_advantages = mb_advantages * b_cvar_weights[mb_inds].detach()

                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Value loss
                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef

                # --- Auxiliary QR-DQN distributional loss ---
                # Prevents quantile collapse: without this, all N quantiles
                # converge to the mean (PPO only sees mean Q), destroying
                # aleatoric uncertainty needed for DAET-Mask W₁ distances.
                if use_qr:
                    qr_loss = agent.compute_qr_loss(
                        obs=get_index_dict(b_obs, mb_inds),
                        actions=b_actions.long()[mb_inds],
                        next_obs=get_index_dict(b_next_obs, mb_inds),
                        rewards=b_rewards[mb_inds],
                        dones=b_transition_dones[mb_inds],
                        kappa=args.quantile_huber_kappa,
                        dt=b_dts[mb_inds],
                        gamma=args.gamma,
                        target_agent=agent_target,
                    )
                    loss = loss + args.qr_loss_coef * qr_loss

                optimizer.zero_grad()
                loss.backward()

                if args.world_size > 1:
                    # batch allreduce ops: see https://github.com/entity-neural-network/incubator/pull/220
                    all_grads_list = []
                    for param in agent.parameters():
                        if param.grad is not None:
                            all_grads_list.append(param.grad.view(-1))
                    all_grads = torch.cat(all_grads_list)
                    dist.all_reduce(all_grads, op=dist.ReduceOp.SUM)
                    offset = 0
                    for param in agent.parameters():
                        if param.grad is not None:
                            param.grad.data.copy_(
                                all_grads[offset : offset + param.numel()].view_as(param.grad.data) / args.world_size
                            )
                            offset += param.numel()

                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl_global > args.target_kl:
                break

        # --- EMA soft update of target network ---
        tau = 0.005
        with torch.no_grad():
            for param, tgt_param in zip(agent.parameters(), agent_target.parameters()):
                tgt_param.data.mul_(1.0 - tau).add_(param.data * tau)

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if local_rank == 0:
            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl_global.item(), global_step)
            writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)
            if use_qr:
                writer.add_scalar("losses/qr_loss", qr_loss.item(), global_step)

            # --- Uncertainty monitoring (per training iteration) ---
            if use_qr and hasattr(agent, 'compute_uncertainty_stats'):
                # Use the last minibatch obs as a representative sample
                with torch.no_grad():
                    u_stats = agent.compute_uncertainty_stats(
                        get_index_dict(b_obs, mb_inds)
                    )
                writer.add_scalar("uncertainty/u_ep_mean", u_stats["u_ep_mean"], global_step)
                writer.add_scalar("uncertainty/u_ep_p90", u_stats["u_ep_p90"], global_step)
                writer.add_scalar("uncertainty/u_ep_max", u_stats["u_ep_max"], global_step)
                writer.add_scalar("uncertainty/w1_mean", u_stats["w1_mean"], global_step)
                writer.add_scalar("uncertainty/w1_max", u_stats["w1_max"], global_step)
                writer.add_scalar("uncertainty/mask_rate", u_stats["mask_rate"], global_step)
                # EC-ROAA specific metrics
                writer.add_scalar("uncertainty/ec_roaa_mask_rate", u_stats.get("ec_roaa_mask_rate", 0.0), global_step)
                writer.add_scalar("uncertainty/cvar_discrepancy_mean", u_stats.get("cvar_discrepancy_mean", 0.0), global_step)
                writer.add_scalar("uncertainty/u_ep_cvar_mean", u_stats.get("u_ep_cvar_mean", 0.0), global_step)
                # Accumulate for end-of-training plots
                hist_u_iterations.append(iteration)
                hist_u_ep_mean.append(u_stats["u_ep_mean"])
                hist_u_ep_p90.append(u_stats["u_ep_p90"])
                hist_u_ep_max.append(u_stats["u_ep_max"])
                hist_w1_mean.append(u_stats["w1_mean"])
                hist_w1_max.append(u_stats["w1_max"])
                hist_mask_rate.append(u_stats["mask_rate"])
                hist_ec_roaa_mask_rate.append(u_stats.get("ec_roaa_mask_rate", 0.0))
                hist_cvar_disc_mean.append(u_stats.get("cvar_discrepancy_mean", 0.0))
                hist_u_ep_cvar_mean.append(u_stats.get("u_ep_cvar_mean", 0.0))

    train_envs.close()
    if local_rank == 0:
        writer.close()
        print(f'exp_name: {exp_name}')

        # ---- End-of-training plots ----
        plot_dir = f"output/plots/{exp_name}"
        os.makedirs(plot_dir, exist_ok=True)

        def _smooth(arr, w=5):
            if len(arr) < w:
                return np.array(arr)
            return np.convolve(arr, np.ones(w) / w, mode='valid')

        # Figure 1: Evaluation metrics (makespan + completed time)
        if hist_iterations:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            iters = np.array(hist_iterations)

            ax1.plot(iters, hist_eval_makespan, label="Makespan", color="#2196F3", linewidth=1.5)
            ax1.plot(iters, hist_eval_completed, label="Completed Time", color="#4CAF50", linewidth=1.5)
            ax1.set_xlabel("Iteration", fontweight="bold")
            ax1.set_ylabel("Time", fontweight="bold")
            ax1.set_title("Evaluation Metrics", fontweight="bold")
            ax1.legend()
            ax1.grid(True, alpha=0.3)

            ax2.plot(iters, hist_eval_distance, label="Distance", color="#FF9800", linewidth=1.5)
            ax2r = ax2.twinx()
            ax2r.plot(iters, hist_eval_hit_count, label="Hit Count", color="#E91E63", linewidth=1.5, linestyle="--")
            ax2.set_xlabel("Iteration", fontweight="bold")
            ax2.set_ylabel("Distance", fontweight="bold", color="#FF9800")
            ax2r.set_ylabel("Hit Count", fontweight="bold", color="#E91E63")
            ax2.set_title("Distance & Hit Count", fontweight="bold")
            ax2.grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, "eval_metrics.png"), dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {plot_dir}/eval_metrics.png")

        # Figure 2: Epistemic uncertainty over training
        if hist_u_iterations:
            u_iters = np.array(hist_u_iterations)
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))

            # Panel 1: U_ep statistics
            ax = axes[0, 0]
            ax.plot(u_iters, hist_u_ep_mean, label="mean", color="#4CAF50", linewidth=1.2)
            ax.plot(u_iters, hist_u_ep_p90, label="p90", color="#FF9800", linewidth=1.2, linestyle="--")
            ax.plot(u_iters, hist_u_ep_max, label="max", color="#F44336", linewidth=1.2, linestyle=":")
            if args.tau_ep > 0:
                ax.axhline(y=args.tau_ep, color="black", linestyle="--", linewidth=1, alpha=0.7,
                           label=f"$\\tau_{{ep}}$ = {args.tau_ep}")
            ax.set_xlabel("Iteration", fontweight="bold")
            ax.set_ylabel("$U_{ep}$", fontweight="bold")
            ax.set_title("Epistemic Uncertainty (CV)", fontweight="bold")
            ax.set_yscale("log")
            # Add readable minor tick labels on log scale
            from matplotlib.ticker import LogLocator, ScalarFormatter
            ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
            ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
            ax.yaxis.set_minor_formatter(ScalarFormatter())
            ax.yaxis.set_major_formatter(ScalarFormatter())
            ax.ticklabel_format(axis='y', style='plain')
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Panel 2: W1 distances
            ax = axes[0, 1]
            ax.plot(u_iters, hist_w1_mean, label="mean", color="#2196F3", linewidth=1.2)
            ax.plot(u_iters, hist_w1_max, label="max", color="#F44336", linewidth=1.2, linestyle=":")
            if args.epsilon_w > 0:
                ax.axhline(y=args.epsilon_w, color="black", linestyle="--", linewidth=1, alpha=0.7,
                           label=f"$\\epsilon_w$ = {args.epsilon_w}")
            ax.set_xlabel("Iteration", fontweight="bold")
            ax.set_ylabel("$W_1$", fontweight="bold")
            ax.set_title("W1 Distance (Greedy vs Others)", fontweight="bold")
            ax.legend()
            ax.grid(True, alpha=0.3)

            # Panel 3: Mask rate
            ax = axes[1, 0]
            ax.plot(u_iters, hist_mask_rate, color="#9C27B0", linewidth=1.2)
            ax.set_xlabel("Iteration", fontweight="bold")
            ax.set_ylabel("Mask Rate", fontweight="bold")
            ax.set_title("DAET Mask Rate (Fraction Pruned)", fontweight="bold")
            ax.set_ylim(-0.05, 1.05)
            ax.grid(True, alpha=0.3)

            # Panel 4: Smoothed U_ep mean
            ax = axes[1, 1]
            smoothed = _smooth(hist_u_ep_mean, w=min(20, max(1, len(hist_u_ep_mean) // 10)))
            ax.plot(u_iters[:len(smoothed)], smoothed, color="#4CAF50", linewidth=1.5)
            ax.set_xlabel("Iteration", fontweight="bold")
            ax.set_ylabel("$U_{ep}$ (smoothed)", fontweight="bold")
            ax.set_title("Smoothed Epistemic Uncertainty", fontweight="bold")
            ax.grid(True, alpha=0.3)

            fig.tight_layout()
            fig.savefig(os.path.join(plot_dir, "uncertainty.png"), dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"  Saved: {plot_dir}/uncertainty.png")

        # Save raw data as npz for later analysis
        np.savez(
            os.path.join(plot_dir, "history.npz"),
            eval_iterations=np.array(hist_iterations),
            eval_makespan=np.array(hist_eval_makespan),
            eval_completed=np.array(hist_eval_completed),
            eval_distance=np.array(hist_eval_distance),
            eval_hit_count=np.array(hist_eval_hit_count),
            u_iterations=np.array(hist_u_iterations),
            u_ep_mean=np.array(hist_u_ep_mean),
            u_ep_p90=np.array(hist_u_ep_p90),
            u_ep_max=np.array(hist_u_ep_max),
            w1_mean=np.array(hist_w1_mean),
            w1_max=np.array(hist_w1_max),
            mask_rate=np.array(hist_mask_rate),
            ec_roaa_mask_rate=np.array(hist_ec_roaa_mask_rate),
            cvar_discrepancy_mean=np.array(hist_cvar_disc_mean),
            u_ep_cvar_mean=np.array(hist_u_ep_cvar_mean),
        )
        print(f"  Saved: {plot_dir}/history.npz")

    if args.profiler:
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats("cumtime")
        stats.dump_stats(f"output/{exp_name}_profile.out")  # 存到文件
