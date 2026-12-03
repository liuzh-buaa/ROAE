import cProfile
import datetime
import os
import pdb
import pstats
import random
import time
import warnings
from dataclasses import dataclass, field
from typing import List, Literal

import gymnasium as gym
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
import tyro
from rich.pretty import pprint
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from algorithms.hetgat import HetGAT
from algorithms.psmdrl import PSMDRLModel
from algorithms.request_transformer import RequestTransformer
from algorithms.ensemble_qrdqn_hetgat_ppo import EnsembleQRDQNHetGAT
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
    total_timesteps: int = 4000000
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
    """apply DAET-Mask pruning during evaluation"""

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
        loaded_checkpoint = torch.load(args.checkpoint_path, map_location=device)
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
                        logits = logits.masked_fill(~daet_mask, -1e9)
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

    if args.world_size > 1:
        for param in agent.parameters():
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

    # TRY NOT TO MODIFY: start the game
    global_step = 0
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
    # for iteration in tqdm(range(1, args.num_iterations + 1)):
    for iteration in range(1, args.num_iterations + 1):
        agent.train()
        agent.training = True
        # Annealing the rate if instructed to do so.
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done
            timestamps[step] = next_timestamp

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()

            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = train_envs.step(action.cpu().numpy())
            next_timestamp = torch.tensor(infos['timestamp']).to(device).view(-1)
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs, next_done = dict_to_batch_tensor(next_obs, torch.float32, device), torch.Tensor(next_done).to(
                device
            )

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
                    dt = torch.ones_like(nextvalues)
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

        # flatten the batch
        b_obs = stack_nested_dicts(obs)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + train_envs.single_action_space.shape)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)

        # Optimizing the policy and value network
        b_inds = np.arange(args.local_batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.local_batch_size, args.local_minibatch_size):
                end = start + args.local_minibatch_size
                mb_inds = b_inds[start:end]

                _, newlogprob, entropy, newvalue = agent.get_action_and_value(
                    get_index_dict(b_obs, mb_inds), b_actions.long()[mb_inds]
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

        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y

        # TRY NOT TO MODIFY: record rewards for plotting purposes
        if local_rank == 0:
            # --- Top-K Action Space Ratio (ASR) monitoring ---
            # Measures what fraction of legal actions are in the Top-K
            # candidate set that the neural network actually sees.
            total_legal = 0
            total_covered = 0
            for s in range(args.num_steps):
                ob = obs[s]
                mask = ob["global"]["action_mask"].to(device).long()  # (B, N)
                sel = ob["global"]["selected_idx"].to(device).long()  # (B, K_max)
                lens = ob["global"]["len"].to(device).long()          # (B,)
                B_loc = mask.size(0)
                n_vac = mask.size(1) - 16  # n_vacancies = n_actions - n_workstations
                for b in range(B_loc):
                    n_legal = mask[b].sum().item()
                    # Workstations are always covered (all 16 get Q-values)
                    n_ws_legal = mask[b, n_vac:].sum().item()
                    # Vacancy candidates covered by Top-K
                    sel_b = sel[b, :lens[b].item()]
                    vac_mask = mask[b, :n_vac]
                    covered_vac = vac_mask.gather(0, sel_b).sum().item()
                    total_legal += n_legal
                    total_covered += n_ws_legal + covered_vac
            asr = total_covered / max(total_legal, 1)
            writer.add_scalar("charts/topk_asr", asr, global_step)
            writer.add_scalar("charts/topk_mask_rate", 1.0 - asr, global_step)

            writer.add_scalar("charts/learning_rate", optimizer.param_groups[0]["lr"], global_step)
            writer.add_scalar("losses/value_loss", v_loss.item(), global_step)
            writer.add_scalar("losses/policy_loss", pg_loss.item(), global_step)
            writer.add_scalar("losses/entropy", entropy_loss.item(), global_step)
            writer.add_scalar("losses/old_approx_kl", old_approx_kl.item(), global_step)
            writer.add_scalar("losses/approx_kl", approx_kl_global.item(), global_step)
            writer.add_scalar("losses/clipfrac", np.mean(clipfracs), global_step)
            writer.add_scalar("losses/explained_variance", explained_var, global_step)
            writer.add_scalar("charts/SPS", int(global_step / (time.time() - start_time)), global_step)

        if iteration % args.evaluation_interval == 0:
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
                            logits = logits.masked_fill(~daet_mask, -1e9)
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
                if (mean_distance < min_distance and args.opt_obj == "distance") or\
                    (mean_makespan < min_makespan and args.opt_obj == "makespan"):
                    min_distance = mean_distance
                    min_makespan = mean_makespan
                    min_completed_time = mean_completed_time
                    min_hit_count = mean_hit_count
                    update_iteration = iteration
                    checkpoint = {
                        "model_state_dict": agent.state_dict(),  # 模型参数
                        "optimizer_state_dict": optimizer.state_dict(),  # 优化器参数
                        "model_config": model_config,
                    }
                    torch.save(checkpoint, f"output/checkpoints/{exp_name}.pt")
                print(
                    f"min distance: {min_distance} min makespan: {min_makespan} min completed time: {min_completed_time} min hit count: {min_hit_count} update iteration: {update_iteration}"
                )

    train_envs.close()
    if local_rank == 0:
        writer.close()
        print(f'exp_name: {exp_name}')

    if args.profiler:
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats("cumtime")
        stats.dump_stats(f"output/{exp_name}_profile.out")  # 存到文件
