"""
收集每个 seed 下每个订单的完成时长 (completion_time - appear_time)，
存储为压缩 npz 文件：shape = (num_seeds, order_num)，int16 类型节省空间。

支持三种模式：
  --mode heuristic  使用启发式策略
  --mode model      使用训练好的模型 checkpoint
  --mode sabs       使用 SABS (SA + Beam Search) 启发式

使用示例：

  # EC-ROAA 模型
  python collect_order_times.py \
    --mode model \
    --model-type ensemble_qrdqn \
    --use-ec-roaa \
    --checkpoint-path output/checkpoints/ec_roaa_checkpoint.pt \
    --soft-allocate \
    --output-name ec_roaa_order_durations

  # DAET 模型（对比）
  python collect_order_times.py \
    --mode model \
    --model-type ensemble_qrdqn \
    --use-daet \
    --checkpoint-path output/checkpoints/daet_checkpoint.pt \
    --soft-allocate \
    --output-name daet_order_durations

  # SABS 启发式
  # sa-time-limit: 是 SA（模拟退火）的每个 instance 的墙钟时间预算（秒）。在每个 seed 的 episode 开始时，SABS 用这段时间运行 SA+BS
  #   来预计算订单分配和货架调度计划。时间越长，SA 探索的邻域解越多，解的质量越好，但每个 instance 的评估也越慢。
  # 现在的执行流程：
  #   1. SA 优化订单分配 → 通过 env.set_sabs_assignment() 注入 env → env 在 dispatch 时使用这个分配
  #   2. BS 优化货架调度 → 通过 shelf priority 指导机器人的取货顺序
  # 订单分配和货架调度联合优化，两部分都在实际执行中生效，符合 Joint 的定义。
  #
  #   本质上是启发式方法吗？
  #
  #   是的。SABS 没有任何可学习参数、没有训练过程、没有梯度更新。它是一个纯组合优化启发式：
  #   - SA 是元启发式搜索
  #   - BS 是带剪枝的动态规划
  #
  #   sa-time-limit 是它唯一的"质量-速度"旋钮——本质是给优化器的计算预算。这类似于 OR-Tools 的
  #   solver_time_limit，跑得越久解越好，但不存在"训练"阶段。
  # 因此，SABS 是一种 Joint 启发式方法（与 JOTP 类似），不需要训练，通过离线规划在每个 instance 上求解。
  python collect_order_times.py \
    --mode sabs \
    --sa-time-limit 6.0 \
    --output-name SABS_6
  # 诊断结果
  #
  #   1. 每个工作站有 ~500 个候选货架 → BS 搜索空间巨大
  #   2. 单次 _evaluate 耗时 7.2 秒 → SA 每个迭代都要调一次
  #   3. SA 需要 38 epochs × K=10 = 380 次 evaluate → 预计需要 2740 秒
  #   4. time_limit=5 时：只够做初始 evaluate + 不到 1 次 SA 迭代，但 initial obj=113 → 最终 60（初始 evaluate 本身就包含了 IBS 的优化）
  #   5. time_limit=120 时：能做约 15 次 SA 迭代，从 60 只改善到 58
  #
  #   _evaluate 太慢（7.2 秒/次），导致 SA 在给定时间内几乎无法搜索。从 5s 到 120s，SA只多跑了十几次迭代，改善微乎其微（60→58）。
  #
  #   ┌──────────────────┬────────────────────────────────────┐
  #   │       参数       │                数值                │
  #   ├──────────────────┼────────────────────────────────────┤
  #   │ 单次 _evaluate   │ 7.2 秒                             │
  #   ├──────────────────┼────────────────────────────────────┤
  #   │ SA 完整温度计划  │ 38 epochs × K=10 = 380 次 evaluate │
  #   ├──────────────────┼────────────────────────────────────┤
  #   │ 完整 SA 所需时间 │ 380 × 7.2 ≈ 2740 秒（~46 分钟）    │
  #   └──────────────────┴────────────────────────────────────┘
  #
  #   实际观测：
  #
  #   ┌────────────┬──────────────────────┬───────────────┬──────┐
  #   │ time_limit │      SA 迭代数       │  rack visits  │ 改善 │
  #   ├────────────┼──────────────────────┼───────────────┼──────┤
  #   │ 5s         │ ~0（只跑了初始 IBS） │ 60            │ —    │
  #   ├────────────┼──────────────────────┼───────────────┼──────┤
  #   │ 120s       │ ~15                  │ 58            │ -2   │
  #   ├────────────┼──────────────────────┼───────────────┼──────┤
  #   │ ~2700s     │ ~380（完整计划）     │ 预计 ~55 左右 │ -5   │
  #   └────────────┴──────────────────────┴───────────────┴──────┘
  #
  #   所以即使跑满完整温度计划（~45 分钟/instance），改善也可能只有几个 rack visits。因为每次 evaluate 7.2 秒的代价太高，SA
  #   能探索的邻域解数量本质上很有限。
  #
  #   这不是 bug，而是问题规模与算法复杂度的匹配问题：原论文 SABS 在 C++ 实现下、|R|=1000 的实验中 SA 时限也只设了 1800 秒（30
  #   分钟）。我们用 Python + 500 候选货架/工作站，单次 evaluate 已经比论文慢很多。
"""
import os
import random
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import torch
import tyro
from tqdm import tqdm

from joars_env import JOARSEnv
from utils import dict_to_batch_tensor, load_layout, preprocess_shortest_paths


@dataclass
class Args:
    seed: int = 1
    """random seed"""

    mode: Literal['heuristic', 'model', 'sabs'] = 'heuristic'
    """evaluation mode: heuristic, model, or sabs"""

    # === Model mode params ===
    checkpoint_path: Optional[str] = None
    """path to model checkpoint (required for mode=model)"""
    model_type: Literal['hetgat', 'request_transformer', 'psmdrl', 'ensemble_qrdqn'] = 'hetgat'
    """model architecture"""
    use_ec_roaa: bool = False
    """apply EC-ROAA soft mask during evaluation (ensemble_qrdqn only)"""
    use_daet: bool = False
    """apply DAET hard mask during evaluation (ensemble_qrdqn only)"""

    # === Heuristic mode params ===
    pickup_heuristic: Literal['nearest', 'tsp', 'earliest', 'max_v'] = 'nearest'
    deliver_heuristic: Literal['nearest', 'tsp', 'earliest', 'min_load'] = 'nearest'
    return_heuristic: Literal['origin', 'nearest'] = 'nearest'
    dispatch_heuristic: Literal['least_workload', 'shortest_queue_first', 'jotp', 'ortools'] = 'least_workload'
    """heuristic strategies"""

    output_name: Optional[str] = None
    """custom output filename (without .npz extension). If None, auto-generated."""

    # === Environment params ===
    dataset_type: str = 'real'
    start_date: str = '0513'
    end_date: str = '0518'
    gap: int = 300
    order_num_l: int = 200
    order_num_r: int = 200
    """dataset"""

    max_len: int = 610
    n_robots: int = 15
    C_shelf: int = 5
    C_sku: int = 2
    soft_allocate: bool = False
    n_cand: int = 10
    batch_allocate: bool = False
    allocate_batch_size: int = 5
    solver_time_limit: float = 10.0
    soft_limit: int = 50
    """env"""

    layout: str = 'geekplus'
    save_dir: str = 'output'
    """config"""

    eval_seed_l: int = 0
    eval_seed_r: int = 99
    """eval range"""

    disable_env_info: bool = True
    """suppress env logs"""

    norm: bool = True
    """use observation normalization (for model mode)"""

    # === SABS mode params ===
    sa_time_limit: float = 6.0
    """SA time budget per instance (seconds, for mode=sabs)"""
    max_beam_width: int = 10
    """IBS maximum beam width (for mode=sabs)"""


def run_heuristic(args, env, env_config, distance_matrix):
    """启发式模式：逐 seed 运行并收集 order_durations"""
    from algorithms.new_heuristic import Heuristic

    env.modify_dispatch_heuristic(args.dispatch_heuristic)
    model_config = {
        'pick': args.pickup_heuristic,
        'deliver': args.deliver_heuristic,
        'return': args.return_heuristic,
        'sparse': True,
        'max_len': args.max_len,
        'distance_matrix': distance_matrix,
        'seed': args.seed,
        'env': env,
    }
    heuristic = Heuristic(model_config=model_config, env_config=env_config)

    all_durations = []
    all_makespans = []
    for seed in tqdm(range(args.eval_seed_l, args.eval_seed_r + 1), desc="Heuristic"):
        obs, _ = env.reset(seed=seed, options='reset_obs')
        heuristic.reset()
        done = False
        while not done:
            action = heuristic.forward({"obs": obs})
            obs, reward, done, truncated, info = env.step(action)
        all_durations.append(info['order_durations'])
        all_makespans.append(info['makespan'])

    return all_durations, all_makespans


def run_sabs(args, env, env_config, distance_matrix):
    """SABS模式：使用 SA + Beam Search 启发式"""
    from algorithms.sabs_heuristic import SABSHeuristic

    env.modify_dispatch_heuristic('sabs')
    model_config = {
        'distance_matrix': distance_matrix,
        'seed': args.seed,
        'env': env,
        'max_beam_width': args.max_beam_width,
        'sa_time_limit': args.sa_time_limit,
    }
    heuristic = SABSHeuristic(model_config=model_config, env_config=env_config)

    all_durations = []
    all_makespans = []
    for seed in tqdm(range(args.eval_seed_l, args.eval_seed_r + 1), desc="SABS"):
        obs, _ = env.reset(seed=seed, options='reset_obs')
        heuristic.reset()
        done = False
        while not done:
            action = heuristic.forward({"obs": obs})
            obs, reward, done, truncated, info = env.step(action)
        all_durations.append(info['order_durations'])
        all_makespans.append(info['makespan'])

    return all_durations, all_makespans


def run_model(args, env, env_config, distance_matrix):
    """模型模式：加载 checkpoint，逐 seed 运行并收集 order_durations"""
    assert args.checkpoint_path is not None, "--checkpoint-path is required for mode=model"

    # 动态导入模型类
    if args.model_type == 'hetgat':
        from algorithms.hetgat import HetGAT as Agent
    elif args.model_type == 'psmdrl':
        from algorithms.psmdrl import PSMDRLModel as Agent
    elif args.model_type == 'ensemble_qrdqn':
        from algorithms.ensemble_qrdqn_hetgat_daet import EnsembleQRDQNHetGAT as Agent
    else:
        from algorithms.request_transformer import RequestTransformer as Agent

    device = torch.device('cpu')

    # 加载 checkpoint
    loaded_checkpoint = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
    model_config = loaded_checkpoint["model_config"]
    model_config["device"] = device
    # 用当前计算的 distance_matrix 覆盖，确保与 env 一致
    if distance_matrix is not None and "distance_matrix" in model_config:
        model_config["distance_matrix"] = distance_matrix

    agent = Agent(model_config)
    agent.load_state_dict(loaded_checkpoint["model_state_dict"])
    agent.to(device)
    agent.eval()
    agent.training = False

    apply_ec_roaa = args.model_type == 'ensemble_qrdqn' and args.use_ec_roaa
    apply_daet = args.model_type == 'ensemble_qrdqn' and args.use_daet
    needs_batch_dim = args.model_type == 'ensemble_qrdqn'

    def _add_batch_dim(d):
        """单 env obs 没有 batch 维度，递归 unsqueeze(0)"""
        if isinstance(d, dict):
            return {k: _add_batch_dim(v) for k, v in d.items()}
        if isinstance(d, torch.Tensor):
            return d.unsqueeze(0)
        return d

    all_durations = []
    all_makespans = []
    with torch.no_grad():
        for seed in tqdm(range(args.eval_seed_l, args.eval_seed_r + 1), desc="Model"):
            obs, _ = env.reset(seed=seed, options='reset_obs')
            done = False

            while not done:
                # 将 obs 转为 batch tensor (batch_size=1)
                batch_obs = dict_to_batch_tensor(obs, torch.float32, device)
                if needs_batch_dim:
                    batch_obs = _add_batch_dim(batch_obs)
                logits = agent.get_logits(batch_obs)

                # 应用 mask
                if apply_ec_roaa:
                    soft_mask = agent.compute_ec_roaa_mask(batch_obs)
                    logits = logits + torch.log(soft_mask.clamp(min=1e-8))
                elif apply_daet:
                    daet_mask = agent.compute_daet_mask(batch_obs)
                    logits = logits.masked_fill(~daet_mask, float('-inf'))

                action = logits.argmax(dim=-1).cpu().numpy()
                if needs_batch_dim:
                    action = action.item()
                obs, reward, done, truncated, info = env.step(action)

            all_durations.append(info['order_durations'])
            all_makespans.append(info['makespan'])

    return all_durations, all_makespans


if __name__ == '__main__':
    args = tyro.cli(Args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    layout = load_layout(args.layout)
    distance_matrix = preprocess_shortest_paths(layout, args.layout)

    env_config = {
        "print_env_info": not args.disable_env_info,
        "seed_l": args.eval_seed_l,
        "seed_r": args.eval_seed_r,
        'layout': args.layout,
        'stage': 'evaluate',
        'max_len': args.max_len,
        'distance_matrix': distance_matrix,
        'dataset_type': args.dataset_type,
        'start_date': args.start_date,
        'end_date': args.end_date,
        'order_num_l': args.order_num_l,
        'order_num_r': args.order_num_r,
        'n_robots': args.n_robots,
        'local_rank': 0,
        'C_shelf': args.C_shelf,
        'C_sku': args.C_sku,
        'use_norm': args.norm if args.mode == 'model' else False,
        'dispatch_heuristic': args.dispatch_heuristic,
        'soft_allocate': args.soft_allocate,
        'n_cand': args.n_cand,
        'batch_allocate': args.batch_allocate,
        'batch_size': args.allocate_batch_size,
        'solver_time_limit': args.solver_time_limit,
        'soft_limit': args.soft_limit,
    }

    env = JOARSEnv(env_config)

    # 根据模式选择运行
    if args.mode == 'heuristic':
        all_durations, all_makespans = run_heuristic(args, env, env_config, distance_matrix)
    elif args.mode == 'sabs':
        all_durations, all_makespans = run_sabs(args, env, env_config, distance_matrix)
    else:
        all_durations, all_makespans = run_model(args, env, env_config, distance_matrix)

    # 组装为 2D 数组，不等长用 -1 填充
    num_seeds = args.eval_seed_r - args.eval_seed_l + 1
    max_orders = max(len(d) for d in all_durations)
    data = np.full((num_seeds, max_orders), -1, dtype=np.int16)
    for i, d in enumerate(all_durations):
        data[i, :len(d)] = d.astype(np.int16)

    makespans = np.array(all_makespans, dtype=np.float64)

    os.makedirs(args.save_dir, exist_ok=True)
    if args.output_name:
        filename = args.output_name if args.output_name.endswith('.npz') else args.output_name + '.npz'
    else:
        filename = f'order_durations_{args.layout}_{args.eval_seed_l}_{args.eval_seed_r}.npz'
    out_path = os.path.join(args.save_dir, filename)
    np.savez_compressed(out_path, durations=data, makespans=makespans)
    print(f"\nSaved: {out_path}")
    print(f"Shape: {data.shape} (seeds x orders), dtype: int16")
    print(f"Makespans shape: {makespans.shape}")
    print(f"File size: {os.path.getsize(out_path) / 1024:.1f} KB")