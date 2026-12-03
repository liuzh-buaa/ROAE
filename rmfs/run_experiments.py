"""
批量实验脚本：[SQF, WLB, OR Tools] x [Nearest, Earliest, TSP] = 9 组合
每跑完一组输出 mean order completion time 指标供确认。
"""
import os
import subprocess
import sys

import numpy as np

# 实验配置（与 script.py 一致）
robot_method_config = {
    'Nearest':  {'pickup': 'nearest',  'deliver': 'nearest',  'return': 'nearest'},
    # 'Earliest': {'pickup': 'earliest', 'deliver': 'earliest', 'return': 'nearest'},
    # 'TSP':      {'pickup': 'tsp',      'deliver': 'tsp',      'return': 'origin'},
}

dispatch_config = {
    # 'SQF':      'shortest_queue_first',
    # 'WLB':      'least_workload',
    # 'OR Tools': 'ortools',
    'JOTP':     'jotp',
}

# 公共参数
COMMON_ARGS = [
    '--layout', 'geekplus',
    '--eval-seed-l', '0',
    '--eval-seed-r', '99',
    '--disable-env-info',
    '--mode', 'heuristic',
]

PYTHON = os.path.join(os.path.dirname(__file__), '.venv', 'bin', 'python')
COLLECT_SCRIPT = os.path.join(os.path.dirname(__file__), 'collect_order_times.py')
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')


def compute_metric(npz_path):
    """与 output/test.py 相同的逻辑：计算 mean per-order completion time"""
    data = np.load(npz_path)['durations']
    total = 0
    for i in range(len(data)):
        valid = data[i][data[i] != -1]
        total += valid.mean()
    return total / len(data)


def run_one(dispatch_name, dispatch_heuristic, robot_name, robot_cfg):
    """运行一组实验并返回指标"""
    # 简洁命名：如 SQF_Nearest, WLB_TSP, ORTools_Earliest
    safe_dispatch = dispatch_name.replace(' ', '')
    out_name = f"{safe_dispatch}_{robot_name}"

    cmd = [
        PYTHON, COLLECT_SCRIPT,
        '--pickup-heuristic', robot_cfg['pickup'],
        '--deliver-heuristic', robot_cfg['deliver'],
        '--return-heuristic', robot_cfg['return'],
        '--dispatch-heuristic', dispatch_heuristic,
        '--output-name', out_name,
    ] + COMMON_ARGS

    print(f"\n{'='*60}")
    print(f"Running: {dispatch_name} + {robot_name}")
    print(f"  pickup={robot_cfg['pickup']} deliver={robot_cfg['deliver']} "
          f"return={robot_cfg['return']} dispatch={dispatch_heuristic}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: {result.stderr}")
        return None

    npz_path = os.path.join(OUTPUT_DIR, f'{out_name}.npz')

    if not os.path.exists(npz_path):
        print(f"ERROR: output file not found: {npz_path}")
        return None

    metric = compute_metric(npz_path)
    print(f"  -> Mean Order Completion Time: {metric:.2f}")
    print(f"  -> File: output/{out_name}.npz")
    return metric


if __name__ == '__main__':
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print(" RMFS Heuristic Experiments: [SQF, WLB, OR Tools] x [Nearest, Earliest, TSP]")
    print("=" * 60)

    results = {}
    for dispatch_name, dispatch_heuristic in dispatch_config.items():
        # JOTP 只和 Nearest 搭配
        if dispatch_name == 'JOTP':
            robot_methods = {'Nearest': robot_method_config['Nearest']}
        else:
            robot_methods = robot_method_config
        for robot_name, robot_cfg in robot_methods.items():
            metric = run_one(dispatch_name, dispatch_heuristic, robot_name, robot_cfg)
            results[(dispatch_name, robot_name)] = metric

    # 汇总表格
    print("\n\n" + "=" * 60)
    print(" Summary: Mean Order Completion Time")
    print("=" * 60)
    header = f"{'Dispatch':<12}" + "".join(f"{r:<12}" for r in robot_method_config.keys())
    print(header)
    print("-" * len(header))
    for dispatch_name in dispatch_config:
        row = f"{dispatch_name:<12}"
        for robot_name in robot_method_config:
            val = results.get((dispatch_name, robot_name))
            row += f"{val:<12.2f}" if val is not None else f"{'ERROR':<12}"
        print(row)
    print("=" * 60)