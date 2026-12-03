import itertools
import subprocess


def run_experiment(robots, orders, soft_alloc, syn, n_cands, dispatch, batch_size, time_limit):
    if not soft_alloc and n_cands != 1:
        print(f"Skipping invalid config: soft_alloc={soft_alloc}, n_cands={n_cands}")
        return
    cmd = [
        "python", "eval_heuristic.py", "--disable-env-info",
        "--n-robots", str(robots),
        "--order-num-l", str(orders),
        "--order-num-r", str(orders),
        "--num-workers", "1",
        "--save-dir", f"output/new_exp5",
        "--dispatch-heuristic", dispatch,
        "--allocate-batch-size", str(batch_size),
        "--solver-time-limit", str(time_limit)
    ]
    # 布尔值参数处理
    if soft_alloc:
        cmd.append("--soft-allocate")
        cmd.extend(["--n-cand", str(n_cands)])
    if syn:
        cmd.extend(["--layout", "syn", "--dataset-type", "syn"])
        # cmd.extend(["--C-shelf", "10", "--C-sku", "4"])
    if dispatch in ['jotp', 'ortools']:
        # cmd.extend(["--pickup_heuristic", "tsp", "--deliver_heuristic", "tsp", "--return_heuristic", "nearest", "--dispatch_heuristic", dispatch])
        cmd.extend(["--pickup_heuristic", "earliest", "--deliver_heuristic", "earliest", "--return_heuristic", "nearest", "--dispatch_heuristic", dispatch])
        # cmd.extend(["--pickup_heuristic", "nearest", "--deliver_heuristic", "nearest", "--return_heuristic", "nearest", "--dispatch_heuristic", dispatch])

    print(f">>> Starting: robots={robots}, orders={orders}, soft={soft_alloc}, dispatch={dispatch}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running experiment: {e}")

def run_all_experiment(robots, orders, syn, batch_size, time_limit):
    cmd = [
        "python", "eval_heuristic.py", "--disable-env-info",
        "--n-robots", str(robots),
        "--order-num-l", str(orders),
        "--order-num-r", str(orders),
        "--num-workers", "1",
        "--save-dir", f"output/new_exp6",
        "--allocate-batch-size", str(batch_size),
        "--solver-time-limit", str(time_limit),
        "--all-exp"
    ]
    if syn:
        cmd.extend(["--layout", "syn", "--dataset-type", "syn"])
        cmd.extend(["--C-shelf", "10", "--C-sku", "4"])

    print(f">>> Starting: robots={robots}, orders={orders}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error running experiment: {e}")

if __name__ == "__main__":
    # 定义实验网格
    robots_configs = [15, 20, 25] * 2
    orders_configs = [200, 500, 1000] * 2
    # soft_alloc_configs = [False] * 6
    soft_alloc_configs = [True] * 6
    syn_configs = [False, False, False] + [True, True, True]
    n_cands_configs = [1] * 6
    # dispatch_configs = ['least_workload'] * 6
    # dispatch_configs = ['jotp'] * 6
    # dispatch_configs = ['ortools'] * 6
    dispatch_configs = ['random'] * 6
    allocate_batch_size_configs = [10] * 6
    solver_time_limit_configs = [5] * 6

    # samll and mid
    # robots_configs = [15, 20] * 2
    # orders_configs = [200, 500] * 2
    # syn_configs = [False, False, True, True]
    # allocate_batch_size_configs = [10] * 4
    # solver_time_limit_configs = [5] * 4

    # robots_configs = [25]
    # orders_configs = [1000]
    # syn_configs = [False]
    # allocate_batch_size_configs = [10]
    # solver_time_limit_configs = [5]

    robots_configs = [15, 20, 25]
    orders_configs = [200, 500, 1000]
    syn_configs = [True] * 3
    allocate_batch_size_configs = [10] * 3
    solver_time_limit_configs = [5] * 3

    # robots_configs = [25]
    # orders_configs = [1000]
    # syn_configs = [True]
    # allocate_batch_size_configs = [10]
    # solver_time_limit_configs = [5]

    # 模式选择: 'product' (全组合) 或 'zip' (按索引对应，即每个 config 的第 i 个元素组成一组实验)
    mode = 'all' 

    if mode == 'all':
        experiments = list(zip(
            robots_configs, orders_configs, syn_configs, allocate_batch_size_configs, solver_time_limit_configs
        ))
        for r, o, s, a, t in experiments:
            run_all_experiment(r, o, s, a, t)
        exit(0)
    elif mode == 'product':
        experiments = list(itertools.product(
            robots_configs, orders_configs, soft_alloc_configs, syn_configs, n_cands_configs,
            dispatch_configs, allocate_batch_size_configs, solver_time_limit_configs
        ))
    elif mode == 'zip':
        # 每个 config 的第一个元素为第一组，第二个为第二组，以此类推
        experiments = list(zip(
            robots_configs, orders_configs, soft_alloc_configs, syn_configs, n_cands_configs,
            dispatch_configs, allocate_batch_size_configs, solver_time_limit_configs
        ))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    for r, o, s, m, n, d, a, t in experiments:
        run_experiment(r, o, s, m, n, d, a, t)