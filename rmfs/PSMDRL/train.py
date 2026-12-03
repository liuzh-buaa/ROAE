import os
import pdb
import tyro
import time
import torch
import pstats
import random
import cProfile
import datetime
import warnings


import gymnasium as gym
import numpy as np
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim

from dataclasses import dataclass, field
from typing import List, Literal, Optional
from rich.pretty import pprint
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from utils import (
    dict_to_batch_tensor,
    get_index_dict,
    load_layout,
    preprocess_shortest_paths,
    stack_nested_dicts,
)
from PSMDRL.model import PSMDRLModel
from PSMDRL.rmfs_mdp_env import PSMDRLEnv


@dataclass
class Args:
    # 基础实验配置
    exp_name: str = os.path.basename(__file__)[:-3]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "cleanRL"
    wandb_entity: Optional[str] = None

    # PPO / RL 训练参数
    total_timesteps: int = 2_000_000  # 总训练步数
    learning_rate: float = 1e-5  # 学习率
    local_num_envs: int = 1  # 每个进程的环境数
    num_steps: int = 128
    anneal_lr: bool = True  # 线性衰减学习率
    gamma: float = 0.999  # 折扣因子
    gae_lambda: float = 0.95  # GAE lambda
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.1
    clip_vloss: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.015
    device_ids: List[int] = field(default_factory=list)
    backend: Literal["gloo", "nccl", "mpi"] = "nccl"
    profiler: bool = False

    # 基础环境配置
    threshold: int = 51
    gap: int = 60
    order_num_l: int = 400
    order_num_r: int = 600
    disable_env_info: bool = False
    train_start_date: str = "0417"
    train_end_date: str = "0508"
    seed_l: int = 0
    seed_r: int = 1000 + 800000 - 1
    reward_factor: float = 1000
    max_len: int = 610
    allow_not_move: bool = True
    n_robots: Optional[int] = None
    use_heuristic_value: bool = False
    layout: str = "geekplus_51"

    # 评估配置
    only_eval: bool = False
    checkpoint_path: Optional[str] = (
        "/home/wangwenrui/private/cjh/code/rmfs/PSMDRL/output/1010-152207/checkpoints/1010-152207.pt"
    )
    eval_start_date: str = "0508"
    eval_end_date: str = "0518"
    eval_seed_l: int = 0
    eval_seed_r: int = 99
    eval_num_envs: int = 5

    # 验证配置
    evaluation_interval: int = 1
    valid_start_date: str = "0508"
    valid_end_date: str = "0518"
    valid_seed_l: int = 0
    valid_seed_r: int = 99
    valid_num_envs: int = 5
    print_all: bool = True
    opt_obj: Literal["distance", "makespan"] = "makespan"

    # 模型结构配置
    embed_dim: int = 256  # embedding 维度
    n_layers: int = 6
    n_heads: int = 4
    torch_compile: bool = False

    # 训练附加配置
    start_anneal_step: int = 1000
    cpu: bool = False
    norm: bool = False
    syn_para: bool = True

    # 运行时计算参数
    local_batch_size: int = 0
    local_minibatch_size: int = 0
    num_envs: int = 0
    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0
    world_size: int = 0


def make_env(env_config):
    def thunk():
        env = PSMDRLEnv(env_config)
        return env

    return thunk


if __name__ == "__main__":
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
        warnings.warn("""Not using distributed mode!""")

    time_str = datetime.datetime.now().strftime("%m%d-%H%M%S")
    exp_name = f"{time_str}"
    run_name = exp_name
    exp_dir = f"PSMDRL/output/{exp_name}"
    checkpoint_dir = f"{exp_dir}/checkpoints/"
    run_dir = f"{exp_dir}/runs/"
    if not args.only_eval:
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(run_dir, exist_ok=True)

    # train logger
    writer = None
    if local_rank == 0 and not args.only_eval:
        if args.track:
            import wandb

            wandb.init(
                project=args.wandb_project_name,
                entity=args.wandb_entity,
                sync_tensorboard=True,
                config=vars(args),
                name=run_name,
                monitor_gym=True,
                save_code=True,
            )
        writer = SummaryWriter(f"{run_dir}")
        writer.add_text(
            "hyperparameters",
            "|param|value|\n|-|-|\n%s" % ("\n".join([f"|{key}|{value}|" for key, value in vars(args).items()])),
        )
        pprint(args)

    # CRUCIAL: note that we needed to pass a different seed for each data parallelism worker
    args.seed += local_rank
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed - local_rank)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    seed_len = (args.seed_r - args.seed_l + 1) // args.world_size
    args.seed_r = args.seed_l + (local_rank + 1) * seed_len - 1
    args.seed_l = args.seed_l + local_rank * seed_len
    num_eval_instances = args.valid_seed_r - args.valid_seed_l + 1
    num_valid_instances = args.valid_seed_r - args.valid_seed_l + 1

    assert (args.eval_seed_r - args.eval_seed_l + 1) % args.world_size == 0
    eval_seed_len = (args.eval_seed_r - args.eval_seed_l + 1) // args.world_size
    args.eval_seed_r = args.eval_seed_l + (local_rank + 1) * eval_seed_len - 1
    args.eval_seed_l = args.eval_seed_l + local_rank * eval_seed_len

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

    layout = load_layout(args.layout)
    distance_matrix = preprocess_shortest_paths(layout, args.layout)

    # env setup
    base_env_config = {
        "print_env_info": not args.disable_env_info,
        "seed_l": None,
        "seed_r": None,
        "layout": args.layout,
        "reward_factor": args.reward_factor,
        "max_len": args.max_len,
        "distance_matrix": distance_matrix,
        "start_date": None,
        "end_date": None,
        "gap": args.gap,
        "threshold": args.threshold,
        "order_num_l": args.order_num_l,
        "order_num_r": args.order_num_r,
        "n_robots": args.n_robots,
        "local_rank": local_rank,
    }

    # train envs
    train_env_config = base_env_config.copy()
    train_env_config["stage"] = "train"
    train_env_config["start_date"] = args.train_start_date
    train_env_config["end_date"] = args.train_end_date
    train_env_configs = [None] * args.local_num_envs
    train_envs_list = []
    T = (args.seed_r - args.seed_l + 1) // args.local_num_envs
    for i in range(args.local_num_envs):
        train_env_configs[i] = train_env_config.copy()
        train_env_configs[i]["seed_l"] = args.seed_l + i * T
        train_env_configs[i]["seed_r"] = args.seed_l + (i + 1) * T
        train_envs_list.append(make_env(train_env_configs[i]))
    train_envs = gym.vector.SyncVectorEnv(train_envs_list)

    # valid envs
    valid_env_config = base_env_config.copy()
    valid_env_config["stage"] = "validate"
    valid_env_config["start_date"] = args.valid_start_date
    valid_env_config["end_date"] = args.valid_end_date
    valid_num_envs = args.valid_num_envs
    valid_env_configs = [None] * valid_num_envs
    valid_envs_list = []
    assert (args.valid_seed_r - args.valid_seed_l + 1) % valid_num_envs == 0
    T = (args.valid_seed_r - args.valid_seed_l + 1) // valid_num_envs
    instance_per_env = T
    for i in range(valid_num_envs):
        valid_env_configs[i] = valid_env_config.copy()
        valid_env_configs[i]["seed_l"] = args.valid_seed_l + i * T
        valid_env_configs[i]["seed_r"] = args.valid_seed_l + (i + 1) * T
        valid_envs_list.append(make_env(valid_env_configs[i]))
    valid_envs = gym.vector.SyncVectorEnv(valid_envs_list)

    # model setup
    model_config = {
        "embed_dim": args.embed_dim,
        "n_heads": args.n_heads,
        "n_layers": args.n_layers,
        "layout": args.layout,
        "device": device,
        "n_robots": args.n_robots,
    }
    Agent = PSMDRLModel

    # 仅评估模型的效果
    if args.only_eval:
        assert args.checkpoint_path is not None
        assert (args.eval_seed_r - args.eval_seed_l + 1) % args.eval_num_envs == 0

        eval_env_config = base_env_config.copy()
        eval_env_config["stage"] = "evaluate"
        eval_env_config["start_date"] = args.eval_start_date
        eval_env_config["end_date"] = args.eval_end_date
        eval_num_envs = args.eval_num_envs
        eval_env_configs = [None] * eval_num_envs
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

        makespans = []
        completed_times = []
        distances = []
        with torch.no_grad():
            for seed in tqdm(
                range((args.eval_seed_r - args.eval_seed_l + 1) // eval_num_envs), desc=f"local rank {local_rank}"
            ):
                env_done_tracker = np.zeros(eval_num_envs, dtype=bool)
                tmp_next_obs, _ = eval_envs.reset(
                    seed=[args.eval_seed_l + seed + instance_per_env * i for i in range(eval_num_envs)],
                    options="reset_obs",
                )
                tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                tmp_done = False
                while not tmp_done:
                    logits = agent.get_logits(tmp_next_obs)
                    tmp_action = logits.argmax(dim=-1)
                    tmp_next_obs, tmp_reward, tmp_terminations, tmp_truncations, tmp_infos = eval_envs.step(
                        tmp_action.cpu().numpy()
                    )
                    tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                    env_done_tracker |= tmp_terminations
                    tmp_done = env_done_tracker.all()

                for i in range(eval_num_envs):
                    makespans.append(tmp_infos["makespan"][i])
                    completed_times.append(tmp_infos["completed_orders_avg_time"][i])
                    distances.append(tmp_infos["distance"][i])

        if args.print_all:
            print(f"local rank: {local_rank} range: [{args.eval_seed_l}, {args.eval_seed_r}]")
            print(makespans)

        mean_makespan_tensor = torch.tensor(makespans, dtype=torch.float32, device=device)
        mean_completed_time_tensor = torch.tensor(completed_times, dtype=torch.float32, device=device)
        mean_distance_tensor = torch.tensor(distances, dtype=torch.float32, device=device)
        if args.world_size > 1:
            dist.all_reduce(mean_makespan_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_completed_time_tensor, dist.ReduceOp.SUM)
            dist.all_reduce(mean_distance_tensor, dist.ReduceOp.SUM)

        if local_rank == 0:
            mean_makespan = mean_makespan_tensor.sum().item() / num_eval_instances
            print(f"mean makespan: {mean_makespan}")
            mean_completed_time = mean_completed_time_tensor.sum().item() / num_eval_instances
            print(f"mean completed time: {mean_completed_time}")
            mean_distance = mean_distance_tensor.sum().item() / num_eval_instances
            print(f"mean distance: {mean_distance}")
        exit(0)

    # 模型训练
    else:
        agent = Agent(model_config).to(device)
        if args.torch_compile:
            agent = torch.compile(agent)

    # optimizer setup
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    if args.syn_para and args.world_size > 1:
        for param in agent.parameters():
            dist.broadcast(param.data, src=0)

    if local_rank == 0:  # 统计参数量
        trainable_params = sum(p.numel() for p in agent.parameters() if p.requires_grad)
        non_trainable_params = sum(p.numel() for p in agent.parameters() if not p.requires_grad)
        print(f"可训练参数: {trainable_params:,}")
        print(f"不可训练参数: {non_trainable_params:,}")

    # Storage setup
    obs = [None] * args.num_steps
    actions = torch.zeros((args.num_steps, args.local_num_envs) + train_envs.single_action_space.shape).to(device)
    logprobs = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    rewards = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    dones = torch.zeros((args.num_steps, args.local_num_envs)).to(device)
    values = torch.zeros((args.num_steps, args.local_num_envs)).to(device)

    # TRY NOT TO MODIFY: start the game
    global_step = 0
    start_time = time.time()
    next_obs, _ = train_envs.reset()
    next_obs = dict_to_batch_tensor(next_obs, torch.float32, device)
    next_done = torch.zeros(args.local_num_envs).to(device)
    min_makespan = 9999999
    min_completed_time = 9999999
    update_iteration = 0
    for iteration in range(1, args.num_iterations + 1):
        agent.train()
        agent.training = True
        # Annealing the rate if instructed to do so.
        if args.anneal_lr and global_step > args.start_anneal_step:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow

        for step in range(0, args.num_steps):
            global_step += args.num_envs
            obs[step] = next_obs
            dones[step] = next_done

            # ALGO LOGIC: action logic
            with torch.no_grad():
                action, logprob, _, value = agent.get_action_and_value(next_obs)
                values[step] = value.flatten()

            actions[step] = action
            logprobs[step] = logprob

            # TRY NOT TO MODIFY: execute the game and log data.
            next_obs, reward, terminations, truncations, infos = train_envs.step(action.cpu().numpy())
            next_done = np.logical_or(terminations, truncations)
            rewards[step] = torch.tensor(reward).to(device).view(-1)
            next_obs = dict_to_batch_tensor(next_obs, torch.float32, device)
            next_done = torch.Tensor(next_done).to(device)

            if not writer:
                continue

        print(f"local_rank: {local_rank}, iteration: {iteration}/{args.num_iterations}")

        # bootstrap value if not done
        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards).to(device)
            lastgaelam = 0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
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

            makespans = []
            completed_times = []
            distances = []

            with torch.no_grad():
                for seed in tqdm(
                    range((args.valid_seed_r - args.valid_seed_l + 1) // valid_num_envs),
                    desc=f"local rank {local_rank}",
                ):
                    env_done_tracker = np.zeros(valid_num_envs, dtype=bool)
                    tmp_next_obs, _ = valid_envs.reset(
                        seed=[args.valid_seed_l + seed + instance_per_env * i for i in range(valid_num_envs)],
                        options="reset_obs",
                    )
                    tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                    tmp_done = False

                    while not tmp_done:
                        logits = agent.get_logits(tmp_next_obs)
                        tmp_action = logits.argmax(dim=-1)
                        tmp_next_obs, tmp_reward, tmp_terminations, tmp_truncations, tmp_infos = valid_envs.step(
                            tmp_action.cpu().numpy()
                        )
                        tmp_next_obs = dict_to_batch_tensor(tmp_next_obs, torch.float32, device)
                        env_done_tracker |= tmp_terminations
                        tmp_done = env_done_tracker.all()

                    for i in range(valid_num_envs):
                        makespans.append(tmp_infos["makespan"][i])
                        completed_times.append(tmp_infos["completed_orders_avg_time"][i])
                        distances.append(tmp_infos["distance"][i])

            if args.print_all:
                print(f"local rank: {local_rank} range: [{args.valid_seed_l}, {args.valid_seed_r}]")
                print(makespans)

            mean_makespan_tensor = torch.tensor(makespans, dtype=torch.float32, device=device)
            mean_completed_time_tensor = torch.tensor(completed_times, dtype=torch.float32, device=device)
            mean_distance_tensor = torch.tensor(distances, dtype=torch.float32, device=device)

            if args.world_size > 1:
                dist.all_reduce(mean_makespan_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_completed_time_tensor, dist.ReduceOp.SUM)
                dist.all_reduce(mean_distance_tensor, dist.ReduceOp.SUM)

            if local_rank == 0:
                print(f"Evaluation: {iteration // args.evaluation_interval}")
                mean_makespan = mean_makespan_tensor.sum().item() / num_eval_instances
                print(f"mean makespan: {mean_makespan}")
                mean_completed_time = mean_completed_time_tensor.sum().item() / num_eval_instances
                print(f"mean completed time: {mean_completed_time}")
                mean_distance = mean_distance_tensor.sum().item() / num_eval_instances
                print(f"mean distance: {mean_distance}")
                writer.add_scalar("experiment/makespan", mean_makespan, global_step)
                writer.add_scalar("experiment/completed_time", mean_completed_time, global_step)
                if mean_makespan < min_makespan and args.opt_obj == "makespan":
                    min_makespan = mean_makespan
                    min_completed_time = mean_completed_time
                    update_iteration = iteration
                    checkpoint = {
                        "model_state_dict": agent.state_dict(),  # 模型参数
                        "optimizer_state_dict": optimizer.state_dict(),  # 优化器参数
                        "model_config": model_config,
                    }
                    torch.save(checkpoint, f"{checkpoint_dir}/{exp_name}.pt")
                print(
                    f"min makespan: {min_makespan} min completed time: {min_completed_time} update iteration: {update_iteration}"
                )

    train_envs.close()
    if local_rank == 0:
        writer.close()
        if args.track:
            wandb.finish()

    if args.profiler:
        profiler.disable()
        stats = pstats.Stats(profiler).sort_stats("cumtime")
        stats.dump_stats(f"{exp_dir}/{exp_name}_profile.out")  # 存到文件

    # CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nnodes=1 --nproc_per_node=4 -m PSMDRL.train --num_steps 48 --n_robots 50 --order_num_l 200 --order_num_r 300 --disable_env_info

    # python -m PSMDRL.train --num_steps 48 --eval_num_envs 2 --n_robots 50 --order_num_l 200 --order_num_r 300 --disable_env_info --only_eval --checkpoint_path xxx
