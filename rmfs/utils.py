import json
import os
import pdb
import random
from collections import Counter
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import networkx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm


def split_by_gap(a, gap):
    """
    参数
    - a: 1D array-like（单调不降）
    - gap: 阈值（相邻两数差 >= gap 时切分）
    返回
    - List[Tuple[int,int]] 每个区间为 (start_idx, end_idx)，end_idx 包含
    """
    arr = np.asarray(a)
    n = arr.size
    if n == 0:
        return []
    if n == 1:
        return [(0, 0)]
    diffs = np.diff(arr)
    cuts = np.nonzero(diffs >= gap)[0]  # 返回索引 i，表示在 i 和 i+1 之间切
    starts = np.concatenate(([0], cuts + 1))
    ends = np.concatenate((cuts, [n - 1]))
    return list(zip(starts.tolist(), ends.tolist()))

def filter_intervals_by_length(intervals, min_len):
    """
    参数
    - intervals: List[Tuple[int,int] 或 Tuple[int,int,int]]
    - min_len: 最小长度阈值（包含端点），例如 min_len=3 表示 end-start+1 >= 3
    返回
    - 过滤后的区间列表，元素形式与输入一致
    """
    if min_len <= 0:
        return list(intervals)
    out = []
    for it in intervals:
        s, e = it
        if e - s + 1 >= min_len:
            out.append((s, e))
    return out


def insert_and_propagate(intervals: List[Tuple[int,int,int]],
                         new_interval: Tuple[int,int,int],
                         place_new_before_equal_start: bool = True
                        ) -> Tuple[List[Tuple[int,int,int]], int, int]:
    """
    将输入/输出的区间从二元组改为三元组 (start, end, id)：
    - intervals: 已有的、按 start 升序且不相交的区间列表 [(l1,r1,id1), (l2,r2,id2), ...]
    - new_interval: 要加入的区间 (l_new, r_new, id_new)；如果不关心 id 可传 id_new=-1
    - place_new_before_equal_start: 若为 True，则当新区间与已有区间 start 相同，优先安排新区间
    返回: (新的区间列表（按开始时间升序，元素为 (start,end,id)）， 所有原有人的结束时间被延后的总和, new_start)
    其余行为与原函数保持一致：计算总延迟并返回 new_start。
    """
    # 支持用户仍传二元组 new_interval 的兼容模式
    if len(new_interval) == 2:
        l_new, r_new = new_interval
        new_id = -1
    else:
        l_new, r_new, new_id = new_interval

    if r_new <= l_new:
        raise ValueError("new_interval must have r > l")

    requests = []
    # 兼容既有 intervals 既可能为二元组也可能为三元组
    for item in intervals:
        if len(item) == 2:
            l, r = item
            orig_id = -1  # 未提供 id 时标记为 -1
        else:
            l, r, orig_id = item
        if r <= l:
            raise ValueError(f"existing interval {item} has r <= l")
        requests.append((l, r - l, True, r, orig_id))

    # new interval (is_existing=False)
    requests.append((l_new, r_new - l_new, False, r_new, new_id))

    # sort by (start, tie-breaker)
    def key_fn(req):
        start, _, is_existing, _, _ = req
        tie = 1 if (is_existing and place_new_before_equal_start) else 0
        if not place_new_before_equal_start:
            tie = 0 if is_existing else 1
        return (start, tie)
    requests.sort(key=key_fn)

    scheduled = []  # list of (start, end, is_existing, original_end, original_id)
    prev_end = -10**30
    total_delay = 0
    new_start = None

    for start_req, dur, is_existing, orig_end, orig_id in requests:
        start = start_req if start_req > prev_end else prev_end
        end = start + dur
        if is_existing:
            total_delay += (end - orig_end)
        if not is_existing:
            new_start = start
        # 保存原 id（existing 的为 orig_id，new 的为 new_id）
        scheduled.append((start, end, is_existing, orig_end, orig_id))
        prev_end = end

    # 生成最终三元组列表 (start, end, id)
    new_intervals = [(s, e, orig_id) for (s, e, _, _, orig_id) in scheduled]
    return new_intervals[::-1], total_delay, new_start

def delete_single_file(file_path: str):
    # 1. 转换为 Path 对象（自动处理路径格式）
    file = Path(file_path)
    
    # 2. 先判断文件是否存在（避免 FileNotFoundError）
    if file.is_file():  # 仅删除文件，不删除目录
        try:
            file.unlink(missing_ok=False)  # missing_ok=False：文件不存在时抛异常
            # print(f"成功删除文件：{file.resolve()}")
        except PermissionError:
            print(f"权限不足，无法删除：{file.resolve()}")
        except Exception as e:
            print(f"删除失败：{str(e)}")
    else:
        print(f"文件不存在或不是普通文件：{file.resolve()}")

def encode(x, y, y_max):
    return x * y_max + y

def decode(action, y_max):
    return action // y_max, action % y_max

def preprocess_shortest_paths(layout, layout_name):
    distance_matrix_path = f'dataset/preprocessed/{layout_name}_distance_matrix.npy'
    if not os.path.exists(distance_matrix_path):
        G = networkx.Graph()
        x_max = layout['x_max']
        y_max = layout['y_max']
        distance_matrix = np.zeros((x_max * y_max, x_max * y_max), dtype=np.int32)
        for x1 in range(x_max):
            for y1 in range(y_max):
                for x2 in range(x1, x_max):
                    for y2 in range(y_max):
                        p = encode(x1, y1, y_max)
                        q = encode(x2, y2, y_max)
                        distance_matrix[p][q] = distance_matrix[q][p] = np.abs(x1 - x2) + np.abs(y1 - y2)
        np.save(distance_matrix_path, distance_matrix)
    else:
        distance_matrix = np.load(distance_matrix_path)
    return distance_matrix


def get_index_dict(x, index):
    if isinstance(x, dict):
        return {k: get_index_dict(v, index) for k, v in x.items()}
    else:
        return x[index]
    
def stack_nested_dicts(dicts):
    """
    把 list 中相同结构的 dict 里的所有 Tensor 在 dim=0 上拼成一个 batch。
    """
    if not dicts:
        raise ValueError("输入列表不能为空")

    # 检查所有 dict 结构一致
    keys = dicts[0].keys()
    for d in dicts:
        if d.keys() != keys:
            raise ValueError("所有 dict 必须具有相同的顶层 keys")

    out = {}
    for k in keys:
        vals = [d[k] for d in dicts]
        first = vals[0]
        if isinstance(first, torch.Tensor):
            # 所有元素都必须是 Tensor，且形状相同
            out[k] = torch.stack(vals, dim=0).flatten(0, 1)
        elif isinstance(first, dict):
            # 递归合并子 dict
            out[k] = stack_nested_dicts(vals)  # type: ignore
        else:
            # 如果有其他类型，可以根据需要扩展，比如 list、int 等
            raise TypeError(f"不支持的类型：{type(first)}，key = {k}")
    return out


def dict_to_batch_tensor(x, dtype, device=None):
    """
    Recursively convert a nested structure of dicts/lists/tuples containing
    numpy arrays, Python lists, ints/floats into torch.Tensors.
    
    :param x: the object to convert
    :param device: torch.device or device str, e.g. "cuda" or "cpu"
    :param dtype: default dtype for numeric types (can override per-array later)
    """
    if isinstance(x, dict):
        return {
            k: dict_to_batch_tensor(v, device=device, dtype=torch.int64 if k in
                                    ['state', 'shelf', 'next_robot', 'action_mask', 'inventory', 'selected_idx', 'len'] else dtype) for k, v in x.items()}
    elif isinstance(x, (list, tuple)):
        raise ValueError
    else:
        # leaf node: numpy array, torch tensor, scalar, etc.
        if isinstance(x, torch.Tensor):
            raise ValueError
        else:
            t = torch.as_tensor(x, dtype=dtype)
        if device is not None:
            t = t.to(device)
        return t


def create_grid_visualization(colors, cell_labels=None, title="网格图", save_path="grid_visualization.png", 
                             grid_color='black', grid_width=1.0, figsize=None, dpi=300, colormap=None):
    """
    创建自定义颜色的网格图并保存为图片
    
    参数:
        colors: 二维数组，形状为(n, m)，每个元素为颜色值
                颜色值可以是:
                - 颜色名称字符串（如'red', 'blue'）
                - RGB元组（如(1, 0, 0)表示红色）
                - 0-1之间的标量值（需配合colormap使用）
        cell_labels: 二维数组，形状为(n, m)，每个元素为单元格内的文本标签（可选）
        title: 图表标题（字符串）
        save_path: 保存图片的路径（字符串）
        grid_color: 网格线的颜色（字符串或RGB元组）
        grid_width: 网格线的宽度（浮点数）
        figsize: 图表大小（元组，如(10, 8)表示宽10英寸，高8英寸）
        dpi: 图片分辨率（每英寸点数）
        colormap: 颜色映射对象，当colors为标量值时使用（如plt.cm.viridis）
    """
    # 获取网格的行数和列数
    n, m = np.array(colors).shape
    
    # 创建图形和轴
    if figsize is None:
        # 自动计算合适的图形大小，每个单元格约1英寸
        figsize = (m, n)
    fig, ax = plt.subplots(figsize=figsize)
    
    # 绘制网格
    for i in range(n + 1):
        ax.axhline(i, color=grid_color, linewidth=grid_width)
    for j in range(m + 1):
        ax.axvline(j, color=grid_color, linewidth=grid_width)
    
    # 填充每个单元格的颜色
    for i in range(n):
        for j in range(m):
            color = colors[i][j]
            # 绘制矩形填充颜色
            rect = plt.Rectangle((j, i), 1, 1, fill=True, color=color, edgecolor='none')
            ax.add_patch(rect)
            
            # 如果提供了单元格标签，则添加文本
            if cell_labels is not None and cell_labels[i][j] is not None:
                ax.text(j + 0.5, i + 0.5, str(cell_labels[i][j]), 
                        ha='center', va='center', color='black', 
                        fontsize=min(figsize[0] * 2, figsize[1] * 2))
    
    # 设置坐标轴范围和标签
    ax.set_xlim(0, m)
    ax.set_ylim(n, 0)  # 反转y轴，使原点位于左上角
    ax.set_aspect('equal')
    ax.set_title(title)
    
    # 隐藏坐标轴刻度
    ax.set_xticks([])
    ax.set_yticks([])
    
    # 如果使用标量值和颜色映射，添加颜色条
    if colormap is not None and isinstance(colors[0][0], (int, float)):
        cmap = plt.cm.get_cmap(colormap)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        plt.colorbar(sm, ax=ax)
    
    # 保存图片
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
    plt.close()
    
    print(f"网格图已保存至: {save_path}")

def read_xmap(k=51):
    with open("dataset/static/map_2_1715935647135.xmap", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    nodes = data['exportMapDto']['exportMapNodeDtoList']
    all_keys = []
    shelves = []
    queues = []
    turns = []
    blockeds = []
    stations = []
    charger_pis = []
    chargers = []
    x_indexes, y_indexes = [], []
    robot_pos = []
    for d in nodes:
        all_keys.append(d['cellType'])
        x_indexes.append(int(d['indexX']))
        y_indexes.append(int(d['indexY']))
        if d['cellType'] == 'SHELF_CELL':
            shelves.append(d)
        elif d['cellType'] == 'QUEUE_CELL':
            queues.append(d)
        elif d['cellType'] == 'TURN_CELL':
            turns.append(d)
        elif d['cellType'] == 'BLOCKED_CELL':
            blockeds.append(d)
        elif d['cellType'] == 'STATION_CELL':
            stations.append(d)
        elif d['cellType'] == 'CHARGER_PI_CELL':
            charger_pis.append(d)
            robot_pos.append([int(d['indexX']), int(d['indexY'])])
        elif d['cellType'] == 'CHARGER_CELL':
            chargers.append(d)
            robot_pos.append([int(d['indexX']), int(d['indexY'])])

    # 2. 用 Counter 统计出现次数
    counter = Counter(all_keys)
    json_dict = {}
    print(counter)
    print(min(x_indexes), max(x_indexes))
    print(min(y_indexes), max(y_indexes))
    min_x = min(x_indexes) - 1
    min_y = min(y_indexes) - 1
    x_max = max(x_indexes) - min_x + 1 + 1
    y_max = max(y_indexes) - min_y + 1 + 1
    json_dict['x_max'] = x_max
    json_dict['y_max'] = y_max
    json_dict['shelves'] = [None] * len(shelves)
    json_dict['workstations'] = []
    json_dict['robots'] = []
    warehouse_map = np.zeros((x_max, y_max), dtype=np.int16)

    for i in range(len(robot_pos)):
        robot_pos[i][0] -= min_x
        robot_pos[i][1] -= min_y
    n_robots = 198
    for i in range(n_robots):
        json_dict['robots'].append(robot_pos[np.random.randint(0, len(robot_pos))])
    # map_df = pd.read_csv(f'dataset/preprocessed/shelf_map_k{k}.csv') old
    map_df = pd.read_csv(f'dataset/preprocessed/shelf_map.csv')
    shelf_map = {}
    for _, row in map_df.iterrows():
        shelf_map[row['shelf_code']] = row['shelf_id']
    # inventory_df = pd.read_csv(f'dataset/preprocessed/filtered_inventory_k{k}.csv') old
    inventory_df = pd.read_csv(f'dataset/preprocessed/preprocessed_inventory.csv')
    json_dict['n_sku_types'] = len(inventory_df['sku_id'].unique())
    pos_df = pd.read_csv('dataset/dynamic/shelf_position.csv')
    # sorted_pos_df = pos_df.sort_values(by='location_y', ascending=True, inplace=False)
    # sorted_pos_df.to_csv('output/sorted_pos_df.csv')
    pos_map = {}
    for _, row in pos_df.iterrows():
        pos_map[(int(row['location_x'] * 1000), int(row['location_y'] * 1000))] = row['code']
    invalid_coords = []
    for shelf in shelves:
        warehouse_map[shelf['indexX'] - min_x, shelf['indexY'] - min_y] = 1
        try:
            key = pos_map[(int(shelf['locationX'] * 1000), int(shelf['locationY'] * 1000))]
            idx = shelf_map[key]
            json_dict['shelves'][idx] = {
                'coord': [shelf['indexX'] - min_x, shelf['indexY'] - min_y],
                'inventory': []
            }
        except:
            invalid_coords.append([shelf['indexX'] - min_x, shelf['indexY'] - min_y])
    j = 0
    for i in range(len(shelves)):
        if json_dict['shelves'][i] is None:
            json_dict['shelves'][i] = {
                'coord': invalid_coords[j],
                'inventory': []
            }
            j += 1
    for _, row in inventory_df.iterrows():
        # json_dict['shelves'][row['shelf_id']]['inventory'].append([int(row['sku_id']), int(row['total_available_num'])]) old
        try:
            json_dict['shelves'][row['shelf_id']]['inventory'].append([int(row['sku_id']), int(row['available_num'])])
        except:
            pdb.set_trace()
    for station in stations:
        if station['indexX'] == 19 or station['indexY'] == 75: # 排除派单表里没有的工作站
            continue
        json_dict['workstations'].append([station['indexX'] - min_x, station['indexY'] - min_y])
        warehouse_map[station['indexX'] - min_x, station['indexY'] - min_y] = 2
    with open(f'layouts/geekplus.json', 'w') as f:
        json.dump(json_dict, f)  
    for i in range(max(y_indexes) - min(y_indexes), -1, -1):
        for j in range(max(x_indexes) - min(x_indexes) + 1):
            if warehouse_map[j][i] == 0:
                print(' ', end='')
            elif warehouse_map[j][i] == 1:
                print('*', end='')
            else:
                print('#', end='')
        print('')

def gen_syn_layout(o):
    json_dict = {}
    x_max = 100
    y_max = 80
    json_dict['x_max'] = x_max
    json_dict['y_max'] = y_max
    json_dict['shelves'] = []
    json_dict['workstations'] = []
    json_dict['robots'] = []
    json_dict['n_sku_types'] = 500
    y_list = []
    for i in range(8):
        start = i * 8 + 1
        y_list.extend(list(range(start, start + 5)))
    for i in range(4 + 6, x_max - 5 - 5, 4):
        for x in [i, i + 1]:
            for y in y_list:
                offset = 5
                shelf = {
                    'coord': [x, y + offset],
                    'inventory': []
                }
                for j in range(json_dict['n_sku_types']):
                    if np.random.randint(0, o) != 0:
                        continue
                    if np.random.randint(0, 9) != 0:
                        shelf['inventory'].append([j, np.random.randint(1, 10)])
                    else:
                        shelf['inventory'].append([j, np.random.randint(1, 200)])
                json_dict['shelves'].append(shelf)
    for x in [0, x_max - 1]:
        for y in range(4, y_max, 10):
            json_dict['workstations'].append([x, y])
    for x in range(15, 35 * 2):
        json_dict['robots'].append([x, 0])
    for x in range(2, x_max - 2, 15):
        json_dict['workstations'].append([x, y_max - 1])
    with open(f'layouts/syn.json', 'w') as f:
        json.dump(json_dict, f)

def load_layout(path):
    with open(f'layouts/{path}.json', 'r', encoding='utf-8') as f:
        layout = json.load(f)
    return layout

def draw(k=1):
    layout_name = f'geekplus_{k}'
    layout = load_layout(layout_name)
    mp_df = pd.read_csv(f'dataset/preprocessed/shelf_map_k{k}.csv')
    mp_dict = mp_df.set_index('shelf_code')['shelf_id'].to_dict()
    df = pd.read_csv(f'dataset/dynamic/05-命中表.csv')
    def f(bin_id):
        return mp_dict[bin_id[:-3]]
    df['shelf_id'] = df['bin_id'].map(f)
    x_max = layout['x_max']
    y_max = layout['y_max']
    offset = 5
    x_max -= offset
    y_max -= offset
    heat_matrix = np.zeros((y_max, x_max), dtype=np.int32)
    xx, yy = [], []
    for i, cnt in df['shelf_id'].value_counts().items():
        x, y = layout['shelves'][i]['coord']
        x -= offset
        y -= offset
        xx.append(x)
        yy.append(y)
        heat_matrix[y_max - y - 1][x] = cnt
    # print(min(xx), max(xx), min(yy), max(yy))
    # 7 37 8 70
    # 40 72
    T = 100
    flag = True
    while flag:
        flag = False
        while True:
            if np.sum(heat_matrix[:2, :]) <= T:
                heat_matrix = np.delete(heat_matrix, 0, axis=0)
                flag = True
            else:
                break
        while True:
            if np.sum(heat_matrix[-2:, :]) <= T:
                heat_matrix = np.delete(heat_matrix, -1, axis=0)
                flag = True
            else:
                break
        while True:
            if np.sum(heat_matrix[:, :2]) <= T:
                heat_matrix = np.delete(heat_matrix, 0, axis=1)
                flag = True
            else:
                break
        while True:
            if np.sum(heat_matrix[:, -2:]) <= T:
                heat_matrix = np.delete(heat_matrix, -1, axis=1)
                flag = True
            else:
                break
    plt.figure(figsize=(heat_matrix.shape[0], heat_matrix.shape[1])) # 设置图表大小
    heatmap = sns.heatmap(
        heat_matrix,
        annot=False,         # 在单元格中显示数值
        fmt=".0f",          # 数值格式（保留一位小数）
        cmap="YlGnBu",      # 配色方案。数字越大，颜色越深。常用的还有 'coolwarm', 'viridis', 'hot'
        linewidths=.5,      # 单元格之间的线条宽度
        cbar=False,           # 显示颜色条（默认为 True）
        square=True
    )

    # 3. 添加标题和轴标签（可选）
    plt.title('Heat Map')

    plt.savefig('output/shelves_heat_map_geekplus.png', bbox_inches='tight')
    exit(0)

def random_split_non_negative(n, k):
    """
    将非负整数n随机分成k个非负整数的和（允许包含0）
    
    参数:
        n: 要分割的非负整数（n >= 0）
        k: 分割的份数（k >= 1）
    
    返回:
        list: 包含k个非负整数的列表，其和为n
    """
    # 检查输入合法性
    if not (isinstance(n, int) and isinstance(k, int) and n >= 0 and k >= 1):
        pdb.set_trace()
        raise ValueError("请确保n是非负整数，k是正整数")
    
    # 特殊情况：n=0时，只能全部分为0
    if n == 0:
        return [0] * k
    
    # 转换思路：先将n+k-1分成k个正整数，再每个数减1（允许出现0）
    # 生成k-1个不重复的分割点（范围在1到n+k-2之间）
    splits = sorted(random.sample(range(1, n + k - 1), k - 1))
    
    # 计算分割后的非负整数
    parts = []
    prev = 0
    for s in splits:
        parts.append(s - prev - 1)  # 减1允许出现0
        prev = s
    parts.append((n + k - 1) - prev - 1)  # 最后一部分
    
    return parts

def preprocess_order_df(k=1):
    order_df = pd.read_csv(f'dataset/dynamic/origin_order.csv')
    inventory_df = pd.read_csv(f'dataset/dynamic/stock_unit.csv')
    replenish_df = pd.read_csv(f'dataset/dynamic/replenish.csv')
    inventory_df = inventory_df[inventory_df['available_num'] > 0]
    s1 = set(order_df['sku_code'].unique())
    s2 = set(inventory_df['sku_code'].unique()) | set(replenish_df['sku_code'].unique())
    s = s1 & s2
    print(len(s), len(s1), len(s2))
    order_df = order_df[order_df['sku_code'].isin(s)]
    inventory_df = inventory_df[inventory_df['sku_code'].isin(s)]
    order_df['sku_id'], uniques_sku = pd.factorize(order_df['sku_code'].astype(object))
    sku_map = {key: idx for idx, key in enumerate(uniques_sku)}
    inventory_df['sku_id'] = inventory_df['sku_code'].map(lambda x: sku_map.get(x))
    inventory_df['shelf_id'], uniques_shelf = pd.factorize(inventory_df['shelf_code'].astype(object))
    # pdb.set_trace()
    shelf_map = {key: idx for idx, key in enumerate(uniques_shelf)}
    n_sku_types = len(s)
    invalid = 0
    # pdb.set_trace()
    map_df = pd.DataFrame({
        'shelf_code': [k for k, v in shelf_map.items()],
        'shelf_id': [v for k, v in shelf_map.items()]
    })
    map_df.to_csv(f'dataset/preprocessed/shelf_map.csv', index=False)

    filtered_replenish = replenish_df[replenish_df['sku_code'].isin(s)].copy()
    filtered_replenish['shelf_id'] = filtered_replenish['shelf_code'].map(shelf_map)
    filtered_replenish['sku_id'] = filtered_replenish['sku_code'].map(sku_map)
    filtered_replenish = filtered_replenish.dropna()
    filtered_replenish['sku_id'] = filtered_replenish['sku_id'].astype(int)

    inventory_df = inventory_df.drop(columns=['shelf_code', 'sku_code', 'bin_code'])
    inventory_df = (
        inventory_df
        .groupby(['shelf_id', 'sku_id'], as_index=False)['available_num']
        .sum()
    )
    # filtered_replenish = filtered_replenish[:10]
    for _, row in tqdm(filtered_replenish.iterrows(), total=len(filtered_replenish)):
        condition = ((inventory_df['sku_id'] == row['sku_id']) & (inventory_df['shelf_id'] == row['shelf_id']))
        # 检查符合条件的行数
        match_count = inventory_df[condition].shape[0]
        # print(inventory_df[condition])
        if match_count == 1:
            inventory_df.loc[condition, 'available_num'] += row['receipt_amount']
        elif match_count == 0:
            inventory_df = inventory_df._append({
                'available_num': row['receipt_amount'],
                'shelf_id': row['shelf_id'],
                'sku_id': row['sku_id']
            }, ignore_index=True)
        else:
            print(f"\n找到{match_count}行符合条件，超过预期数量")
            assert False

    for i in tqdm(range(n_sku_types)):
        a = order_df[order_df['sku_id'] == i]['num'].sum()
        b = inventory_df[inventory_df['sku_id'] == i]['available_num'].sum()
        if a > b:
            idxs = list(inventory_df[inventory_df['sku_id'] == i].index)
            invalid += 1
            parts = random_split_non_negative(int(a - b + random.randint(10, 20)), len(idxs))
            # # 随机补多一点 SKU，分配到所有包含该 SKU 货架上（为了尽量保留原有数据特征）
            for j, idx in enumerate(idxs):
                inventory_df.loc[idx, 'available_num'] += parts[j]
    print(invalid)
    # pdb.set_trace()
    order_df.to_csv('dataset/preprocessed/preprocessed_origin_order.csv', index=False)
    inventory_df.to_csv('dataset/preprocessed/preprocessed_inventory.csv', index=False)

if __name__ == "__main__":
    k = 1
    # print(a, b)
    # pdb.set_trace()
    # draw()
    random.seed(0)
    np.random.seed(0)
    # preprocess_order_df()
    # read_xmap(k)
    # exit(0)
    # file = 'geekplus_1'
    o = 20
    gen_syn_layout(o)
    # exit(0)
    file = f'syn'
    with open(f'layouts/{file}.json', 'r', encoding='utf-8') as f:
        json_data = json.load(f)
    x_max = json_data['x_max']
    y_max = json_data['y_max']
    colors = [['white'] * x_max for _ in range(y_max)]
    for workstation in json_data['workstations']:
        x, y = workstation
        colors[y_max - 1 - y][x] = 'black'
    for shelf in json_data['shelves']:
        x, y = shelf['coord']
        colors[y_max - 1 - y][x] = 'blue'
    create_grid_visualization(colors, title=f"{file}_layout", save_path=f"output/{file}.png")

def km_algorithm(weights):
    """
    基于 Scipy 的最大权二分图匹配封装 (工程最佳实践)
    :param weights: 权重矩阵 (numpy array or list of lists)
    :return: (total_weight, matches)
    """
    # 1. 转换为 numpy 数组以进行矩阵运算
    w_matrix = np.array(weights)
    
    # 2. 处理 NaN 或 无穷大 (可选，视具体需求而定，这里假设输入是合法的数值)
    # w_matrix[np.isinf(w_matrix)] = -1e9 

    # 3. 转换为最小权匹配问题
    # KM算法求最大权，linear_sum_assignment 求最小成本
    # 方法：对权重取反
    cost_matrix = -w_matrix
    
    # 4. 求解
    # row_ind 是行索引，col_ind 是对应的列索引
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    # 5. 格式化输出
    # 提取匹配对
    matches = list(zip(row_ind, col_ind))
    
    # 计算原始权重的总和
    total_weight = w_matrix[row_ind, col_ind].sum()
    
    # 返回原生 Python 类型 (float/int, list) 而不是 numpy 类型
    return float(total_weight), matches