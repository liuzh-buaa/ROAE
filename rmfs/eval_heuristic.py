import datetime
import multiprocessing as mp
import os
import pdb
import random
import time
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd
import torch
import tyro
from cprint import *
from tqdm import tqdm

from algorithms.new_heuristic import Heuristic
from joars_env import JOARSEnv
from utils import load_layout, preprocess_shortest_paths


@dataclass
class Args:
    seed: int = 1
    """seed of the experiment"""

    profiler: bool = False
    """profiler"""

    dataset_type: str = 'real'
    start_date: str = '0513'
    end_date: str = '0518'
    gap: int = 300
    order_num_l: int = 200
    order_num_r: int = 200
    """dataset"""

    env: str = "joars"
    disable_env_info: bool = False
    reward_factor: float = 1
    max_len: int = 610
    n_robots: int = 30
    C_shelf: int = 5
    C_sku: int = 2
    soft_allocate: bool = False
    all_exp: bool = False
    n_cand: int = 10
    batch_allocate: bool = False
    allocate_batch_size: int = 5
    solver_time_limit: float = 10.0
    soft_limit: int = 50
    """env"""

    layout: str = 'geekplus'
    save_dir: str = 'output/heuristic_result'
    """config"""
    
    eval_seed_l: int = 0
    eval_seed_r: int = 99
    """eval config"""

    pickup_heuristic: Optional[Literal['nearest', 'random', 'shortest_queue_first', 'tsp', 'earliest', 'max_v']] = None
    deliver_heuristic:  Optional[Literal['nearest', 'random', 'shortest_queue_first', 'earliest', 'tsp', 'min_load']] = None
    return_heuristic:  Optional[Literal['origin', 'nearest', 'random']] = None
    dispatch_heuristic: Optional[Literal['random', 'shortest_queue_first', 'least_workload', 'fcfs', 'jotp', 'ortools']] = None
    """heuristic"""

    num_workers: int = 1  # 添加进程数参数


def eval_single_seed(seed, env_type, env_config, model_config, dispatch_method):
    # 在子进程中导入，避免序列化问题
    from algorithms.new_heuristic import Heuristic
    from joars_env import JOARSEnv

    env = JOARSEnv(env_config)
    
    env.modify_dispatch_heuristic(dispatch_method)
    heuristic_module = Heuristic(model_config=model_config, env_config=env_config)
    
    obs, _ = env.reset(seed=seed, options='reset_obs')
    done = False
    total_reward = 0
    heuristic_module.reset()

    while not done:
        model_outputs = heuristic_module.forward({"obs": obs})
        obs, reward, done, truncated, info = env.step(model_outputs)
        total_reward += reward
    
    return total_reward, info['distance'], info['makespan'], info['orders_completed_time'], info['hit_count']


def eval_single_seed_wrapper(args):
    """包装函数，用于 imap 传参"""
    return eval_single_seed(*args)

if __name__ == '__main__':
    args = tyro.cli(Args)
    if args.all_exp:
        pickup_choices = ['nearest', 'tsp', 'earliest']
        deliver_choices = ['nearest', 'tsp', 'earliest']
        return_choices = ['nearest', 'origin']
        # dispatch_choices = ['jotp']
        # dispatch_choices = ['ortools']
        # dispatch_choices = ['jotp', 'ortools']
        dispatch_choices = ['least_workload', 'shortest_queue_first']
        # dispatch_choices = ['shortest_queue_first', 'jotp', 'ortools', 'least_workload']
    elif not args.soft_allocate:
        pickup_choices = ['nearest', 'tsp', 'earliest']
        deliver_choices = ['nearest', 'tsp', 'earliest']
        return_choices = ['nearest', 'origin']
        dispatch_choices = ['least_workload', 'shortest_queue_first']
        # dispatch_choices = ['least_workload', 'shortest_queue_first', 'ortools']
    else:
        pickup_choices = ['max_v']
        # deliver_choices = ['min_load']
        # return_choices = ['nearest']
        deliver_choices = ['nearest', 'min_load']
        return_choices = ['nearest', 'origin']
        dispatch_choices = ['random']
    time_string = datetime.datetime.now().strftime("%m%d-%H%M%S")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    local_rank = 0

    layout = load_layout(args.layout)
    distance_matrix = preprocess_shortest_paths(layout, args.layout)
    eval_env_config = {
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
        'local_rank': local_rank,
        'C_shelf': args.C_shelf,
        'C_sku': args.C_sku,
        'use_norm': False,
        'dispatch_heuristic': args.dispatch_heuristic,
        'soft_allocate': args.soft_allocate,
        'n_cand': args.n_cand,
        'batch_allocate': args.batch_allocate,
        'batch_size': args.allocate_batch_size, # 映射为环境所需的 batch_size
        'solver_time_limit': args.solver_time_limit,
        'soft_limit': args.soft_limit,
    }
    env = JOARSEnv(eval_env_config)

    os.makedirs(args.save_dir, exist_ok=True)

    method_list = []
    n_shelves = len(layout['shelves'])
    shelf_requests_count = np.zeros((n_shelves), dtype=np.int32)
    
    def eval(env: JOARSEnv, heuristic_module: Heuristic, pickup_method, deliver_method, return_method, dispatch_method):
        st = time.time()
        seeds = list(range(args.eval_seed_l, args.eval_seed_r + 1))
        
        # 准备子进程所需的配置
        model_config = {
            'pick': pickup_method,
            'deliver': deliver_method,
            'return': return_method,
            'sparse': True,
            'max_len': args.max_len,
            'distance_matrix': distance_matrix,
            'seed': args.seed,
        }

        # 准备参数列表
        task_args = [(s, args.env, eval_env_config, model_config, dispatch_method) for s in seeds]
        if args.num_workers == 1:
            rewards, distances, makespans, completed_times, hit_counts = [], [], [], [], []
            for task_arg in tqdm(task_args, desc="Evaluating"):
                obs, _ = env.reset(seed=task_arg[0], options='reset_obs')
                done = False
                total_reward = 0
                heuristic_module.reset()

                while not done:
                    model_outputs = heuristic_module.forward({"obs": obs})
                    obs, reward, done, truncated, info = env.step(model_outputs)
                    total_reward += reward
                reward, distance, makespan, completed_time, hit_count =\
                    total_reward, info['distance'], info['makespan'], info['orders_completed_time'], info['hit_count']
                rewards.append(reward)
                distances.append(distance)
                makespans.append(makespan)
                completed_times.append(completed_time)
                hit_counts.append(hit_count)
                print(distance)
                print(makespan)
                print(completed_time)
                print(hit_count)
        else:
            # 使用 imap 配合 tqdm 实现实时进度显示
            with mp.Pool(processes=args.num_workers) as pool:
                results = list(tqdm(
                    pool.imap(eval_single_seed_wrapper, task_args), 
                    total=len(seeds),
                    desc="Evaluating"
                ))
            rewards, distances, makespans, completed_times, hit_counts = zip(*results)
        
        ed = time.time()
        print(f'Eval time: {ed - st}')
        mean_reward = sum(rewards) / len(rewards)
        print(f'mean reward: {mean_reward}')
        mean_distance = sum(distances) / len(distances)
        print(f'mean distance: {mean_distance}')
        mean_makespan = sum(makespans) / len(makespans)
        print(f'mean makespan: {mean_makespan}')
        mean_completed_time = sum(completed_times) / len(completed_times)
        print(f'mean completed time: {mean_completed_time}')
        mean_hit_count = sum(hit_counts) / len(hit_counts)
        print(f'mean hit count: {mean_hit_count}\n')
        return ed - st, mean_reward, mean_distance, mean_makespan, mean_completed_time, mean_hit_count

    distances = []
    makespans = []
    completed_times = []
    hit_counts = []
    rewards = []
    runtimes = []
    inference_times = []

    for pickup_method in pickup_choices:
        if args.pickup_heuristic and pickup_method != args.pickup_heuristic:
            continue
        for deliver_method in deliver_choices:
            if args.deliver_heuristic and deliver_method != args.deliver_heuristic:
                continue
            if args.all_exp and pickup_method != deliver_method:
                continue
            for return_method in return_choices:
                if args.return_heuristic and return_method != args.return_heuristic:
                    continue
                if args.all_exp:
                    if pickup_method in ['nearest', 'earliest'] and return_method == 'origin':
                        continue
                    if pickup_method in ['tsp'] and return_method != 'origin':
                        continue
                for dispatch_method in dispatch_choices:
                    if args.dispatch_heuristic and dispatch_method != args.dispatch_heuristic:
                        continue
                    if dispatch_method == 'jotp' and pickup_method != 'nearest':
                        continue
                    env.modify_dispatch_heuristic(dispatch_method)
                    heuristic_module = Heuristic(
                        model_config={
                            'pick': pickup_method,
                            'deliver': deliver_method,
                            'return': return_method,
                            'sparse': True,
                            'max_len': args.max_len,
                            'distance_matrix': distance_matrix,
                            'seed': args.seed,
                            'env': env
                        },
                        env_config=eval_env_config
                    )
                    print(pickup_method, deliver_method, return_method, dispatch_method)
                    runtime, reward, distance, makespan, completed_time, hit_count = eval(
                        env, heuristic_module, pickup_method, deliver_method, return_method, dispatch_method
                    )
                    method_list.append(pickup_method + ' ' + deliver_method + ' ' + return_method + ' ' + dispatch_method)
                    distances.append(distance)
                    makespans.append(makespan)
                    completed_times.append(completed_time)
                    hit_counts.append(hit_count)
                    rewards.append(reward)
                    runtimes.append(runtime)

                    if distance == min(distances):
                        distance_best_method = (pickup_method, deliver_method, return_method, dispatch_method)
                    if makespan == min(makespans):
                        makespan_best_method = (pickup_method, deliver_method, return_method, dispatch_method)
                    if completed_time == min(completed_times):
                        completed_time_best_method = (pickup_method, deliver_method, return_method, dispatch_method)
                    if hit_count == min(hit_counts):
                        hit_count_best_method = (pickup_method, deliver_method, return_method, dispatch_method)
                    
    mean_distance = sum(distances) / len(distances)
    print(f'mean distance: {mean_distance}, min distance: {min(distances)} {distance_best_method}')
    
    mean_makespan = sum(makespans) / len(makespans)
    print(f'mean makespan: {mean_makespan}, min makespan: {min(makespans)} {makespan_best_method}')

    mean_completed_time = sum(completed_times) / len(completed_times)
    print(f'mean completed time: {mean_completed_time}, min completed time: {min(completed_times)} {completed_time_best_method}')

    mean_hit_count = sum(hit_counts) / len(hit_counts)
    print(f'mean hit count: {mean_hit_count}, min hit count: {min(hit_counts)} {hit_count_best_method}')
    
    data = {
        'method': method_list,
        'distance': distances,
        'makespan': makespans,
        'completed_time': completed_times,
        'hit_count': hit_counts,
        'reward': rewards,
        'runtime': runtimes
    }
    df_columns = pd.DataFrame(data).sort_values(by='makespan')
    df_columns.to_csv(f'{args.save_dir}/{args.layout}_{args.n_robots}_{args.order_num_r}_{args.C_shelf}_{args.C_sku}_{str(args.soft_allocate)}_{args.n_cand}_{str(args.batch_allocate)}_{args.allocate_batch_size}_{args.solver_time_limit}_{args.soft_limit}_{time_string}.csv', index=False)
