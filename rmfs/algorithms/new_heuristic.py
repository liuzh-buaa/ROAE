import itertools
import pdb

import numpy as np

from common_args import RobotState
from utils import encode, load_layout


class Heuristic(object):

    def __init__(self, model_config, **kwargs):
        layout_path = kwargs['env_config']['layout']
        self.distance_matrix = model_config['distance_matrix']
        layout = load_layout(layout_path)
        self.n_robots = len(layout['robots'])
        self.n_workstations = len(layout['workstations'])
        self.n_shelves = len(layout['shelves'])
        self.n_vacancies = self.n_shelves
        self.shelves = layout['shelves']
        self.workstations = layout['workstations']
        self.model_config = model_config
        self.max_len = model_config['max_len']
        self.robot_target = [[] for _ in range(self.n_robots)]
        self.y_max = layout['y_max']
        self.seed = model_config['seed']
        self.env = model_config['env']

    def reset(self):
        self.rng = np.random.default_rng(self.seed)

    def _get_pos_id(self, coord):
        return encode(coord[0], coord[1], self.y_max)

    def _solve_tsp_path(self, start_coord, nodes_indices, end_coord):
        """
        计算从 start_coord 出发，访问所有 nodes_indices (工作站)，最后回到 end_coord 的最短路径和距离。
        nodes_indices: list of workstation indices
        """
        if not nodes_indices:
            # 没有需求，直接去终点
            s_id = self._get_pos_id(start_coord)
            e_id = self._get_pos_id(end_coord)
            return self.distance_matrix[s_id][e_id], []

        # 获取所有关键点的坐标和ID
        # 0: start, 1..N: workstations, N+1: end
        points = [start_coord] + [self.env.workstations[i]['coord'] for i in nodes_indices] + [end_coord]
        point_ids = [self._get_pos_id(p) for p in points]
        
        n_nodes = len(nodes_indices)
        
        # 如果节点少，使用全排列 (Brute-force TSP)
        min_dist = float('inf')
        best_perm = None
        
        for perm in itertools.permutations(range(n_nodes)):
            # Start -> First WS
            d = self.distance_matrix[point_ids[0]][point_ids[perm[0] + 1]]
            # WS -> WS
            for i in range(n_nodes - 1):
                u = point_ids[perm[i] + 1]
                v = point_ids[perm[i+1] + 1]
                d += self.distance_matrix[u][v]
            # Last WS -> End
            d += self.distance_matrix[point_ids[perm[-1] + 1]][point_ids[-1]]
            
            if d < min_dist:
                min_dist = d
                best_perm = perm
        
        best_path_indices = [nodes_indices[i] for i in best_perm]
        return min_dist, best_path_indices

    def forward(self, batch, **kwargs):
        obs = batch['obs']
        robot_id = int(obs['global']['next_robot'])
        robots_obs = obs['robots']
        workstations_obs = obs['workstations']
        shelves_obs = obs['shelves']
        vacancies_obs = obs['vacancies']
        action_mask = obs['global']['action_mask']
        indices_of_ones = np.where(action_mask == 1)[0]
        if indices_of_ones.size == 0:
            assert robots_obs['state'][robot_id] in [RobotState.END.value, RobotState.RETURN.value]
            return 0
        target = None        
        if robots_obs['state'][robot_id] == RobotState.RETURN.value:
            if self.model_config['pick'] == 'tsp':
                best_vacancy = None
                min_total_cost = float('inf')

                robot_coord = self.env.robots[robot_id]['coord']
                r_pos_id = self._get_pos_id(robot_coord)

                for vacancy_idx in indices_of_ones:
                    shelf_id = vacancies_obs['state'][vacancy_idx]
                    vacancy_coord = self.env.vacancies[vacancy_idx]['coord']
                    v_pos_id = self._get_pos_id(vacancy_coord)

                    # 1. 计算 Robot -> Shelf 距离
                    dist_r_s = self.distance_matrix[r_pos_id][v_pos_id]

                    # 2. 找出该货架需要去的所有工作站
                    required_ws_indices = []
                    for w_id in range(self.n_workstations):
                        if len(self.env.shelves[shelf_id]['requests'][w_id]) > 0:
                            required_ws_indices.append(w_id)
                    
                    # 如果软分配模式下，可能没有硬性 request，但有 v 值，这里暂只考虑硬性 request
                    # 如果没有 request，TSP 距离为 0 (Shelf -> Shelf)
                    
                    # 3. 计算 TSP: Shelf -> WSs -> Shelf (原位归还)
                    tsp_dist, ws_path = self._solve_tsp_path(
                        start_coord=vacancy_coord,
                        nodes_indices=required_ws_indices,
                        end_coord=vacancy_coord
                    )

                    total_cost = dist_r_s + tsp_dist

                    if total_cost < min_total_cost:
                        min_total_cost = total_cost
                        best_vacancy = vacancy_idx
                
                target = best_vacancy

            elif self.model_config['pick'] == 'random':
                 target = self.rng.choice(indices_of_ones, size=1)[0]
            elif self.model_config['pick'] == 'nearest':
                for i in indices_of_ones:
                    if target is None or vacancies_obs['distance'][i] < vacancies_obs['distance'][target]:
                        target = i
            elif self.model_config['pick'] == 'max_v':
                for i in indices_of_ones:
                    if target is None or\
                        shelves_obs['v'][vacancies_obs['state'][i]] > shelves_obs['v'][vacancies_obs['state'][target]]:
                        target = i
            elif self.model_config['pick'] == 'shortest_queue_first':
                target = indices_of_ones[0]
                obj = 99999
                for i in indices_of_ones:
                    shelf_id = vacancies_obs['state'][i]
                    min_time = 99999
                    for j in range(self.n_workstations):
                        if len(self.env.shelves[shelf_id]['requests'][j]) > 0:
                            min_time = min(min_time, workstations_obs['current_queue_time'][j])
                    if min_time < obj:
                        obj = min_time
                        target = i
            elif self.model_config['pick'] == 'earliest':
                target = indices_of_ones[0]
                obj = 99999
                for i in indices_of_ones:
                    shelf_id = vacancies_obs['state'][i]
                    min_time = 99999
                    for j in range(self.n_workstations):
                        if len(self.env.shelves[shelf_id]['requests'][j]) > 0:
                            for request_id in self.env.shelves[shelf_id]['requests'][j]:
                                _, _, order_id, _, _ = self.env.requests[request_id]
                                order_time = self.env.orders[order_id][0]
                                min_time = min(min_time, order_time)
                    if min_time < obj:
                        obj = min_time
                        target = i
                p = []
                shelf_id = vacancies_obs['state'][target]
                for j in range(self.n_workstations):
                    if len(self.env.shelves[shelf_id]['requests'][j]) > 0:
                        tmp = 99999
                        for request_id in self.env.shelves[shelf_id]['requests'][j]:
                            _, _, order_id, _, _ = self.env.requests[request_id]
                            order_time = self.env.orders[order_id][0]
                            tmp = min(tmp, order_time)
                        p.append((tmp, j))
                p.sort()
                self.robot_target[robot_id] = [workstation_id for (_, workstation_id) in p]
                # TODO 在这里确定路线后，在路上可能有新订单到来，导致路线不准确
        elif robots_obs['state'][robot_id] in [RobotState.PICK.value, RobotState.QUEUE.value]:
            if self.model_config['deliver'] == 'random':
                start = -1
                for i in range(len(indices_of_ones)):
                    if indices_of_ones[i] >= self.n_vacancies:
                        start = i
                        break
                if start != -1:
                    target = self.rng.choice(indices_of_ones[start:], size=1)[0]
            elif self.model_config['deliver'] == 'nearest':
                for i in indices_of_ones:
                    if i >= self.n_vacancies and\
                        (target is None or workstations_obs['distance'][i - self.n_vacancies] < workstations_obs['distance'][target - self.n_vacancies]):
                        target = i
            elif self.model_config['deliver'] == 'shortest_queue_first':
                for i in indices_of_ones:
                    if i >= self.n_vacancies and\
                        (target is None or\
                         workstations_obs['current_queue_time'][i - self.n_vacancies] < workstations_obs['current_queue_time'][target - self.n_vacancies]):
                        target = i
            elif self.model_config['deliver'] == 'earliest':
                if self.robot_target[robot_id]:
                    target = self.robot_target[robot_id][0] + self.n_vacancies
                    self.robot_target[robot_id].pop(0)
            elif self.model_config['deliver'] == 'tsp':
                if not self.robot_target[robot_id]:
                    shelf_id = robots_obs['shelf'][robot_id]
                    p = []
                    for i in range(self.n_workstations):
                        if len(self.env.shelves[shelf_id]['requests'][i]) > 0:
                            p.append(i)
                    best_cost = 9999999
                    for perm in itertools.permutations(p):
                        cost = 0
                        coords = [robots_obs['coord'][robot_id]]
                        for i in perm:
                            coords.append(workstations_obs['coord'][i])
                        for i in range(len(coords)):
                            cost += abs(coords[i][0] - coords[i - 1][0]) + abs(coords[i][1] - coords[i - 1][1])
                        if cost < best_cost:
                            best_cost = cost
                            self.robot_target[robot_id] = list(perm)
                if self.robot_target[robot_id]:
                    target = self.robot_target[robot_id][0] + self.n_vacancies
                    self.robot_target[robot_id].pop(0)
            elif self.model_config['deliver'] == 'min_load':
                for i in indices_of_ones:
                    if i >= self.n_vacancies and (target is None or\
                        workstations_obs['load'][i - self.n_vacancies] < workstations_obs['load'][target - self.n_vacancies]):
                        target = i
        
        if robots_obs['state'][robot_id] == RobotState.QUEUE.value and target is None:
            if self.model_config['return'] == 'random':
                target = self.rng.choice(indices_of_ones, size=1)[0]
            elif self.model_config['return'] == 'nearest':
                for i in indices_of_ones:
                    if target is None or vacancies_obs['distance'][i] < vacancies_obs['distance'][target]:
                        target = i
            elif self.model_config['return'] == 'origin':
                target = robots_obs['shelf'][robot_id]

        if target is None:
            target = self.rng.choice(indices_of_ones, size=1)[0]
        return target