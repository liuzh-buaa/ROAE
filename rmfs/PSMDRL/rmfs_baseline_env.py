# 挑选机器人、货架、工作站、存储区的动作决策环境
# 一次决策顺序：机器人->货架->工作站->存储区，完成一个循环后继续选择机器人
import heapq
import pdb
import os
import json
import random

import gymnasium as gym
import numpy as np
import pandas as pd

from cprint import *
from itertools import cycle
from utils import encode, load_layout, preprocess_shortest_paths
from PSMDRL.tools import LOGLEVEL, RobotState, Event, DecisionStage, GroupedQueueList


class PSMDRLEnv(gym.Env):
    def __init__(self, config: dict):
        super(PSMDRLEnv, self).__init__()
        self.config = config
        self.local_rank = config["local_rank"]
        # 环境布局相关配置
        layout = load_layout(config["layout"])
        self.distance_matrix = config["distance_matrix"]
        self.n_robots = config["n_robots"] if config["n_robots"] else len(layout["robots"])  # 机器人数量
        self.n_workstations = len(layout["workstations"])  # 工作站数量
        self.n_shelves = len(layout["shelves"])  # 货架数量
        self.n_storages = self.n_shelves  # storage数量等于货架数量
        self.n_actions = 1 + self.n_robots + self.n_shelves + self.n_workstations + self.n_storages  # 动作数量
        self.x_max = layout["x_max"]
        self.y_max = layout["y_max"]
        self.layout = layout
        # 打印环境信息
        self.print_env_info = config["print_env_info"]
        # 当前环境状态
        self.stage = config["stage"]
        # seed 相关
        self.seed_pool = cycle(range(config["seed_l"], config["seed_r"] + 1))
        self.seed_iter = iter(self.seed_pool)
        self.instance_idx = -1
        # reward
        self.reward_factor = config.get("reward_factor", 1)
        # 加载订单数据
        self.max_len = config.get("max_len", 1000)
        self.threshold = self.config.get("threshold", 51)
        orders_df = pd.read_csv(f"dataset/preprocessed/filtered_pick_list_k{self.threshold}.csv")
        orders_df["generate_time"] = pd.to_datetime(orders_df["generate_time"])
        start_date = self.config.get("start_date", "0417")
        end_date = self.config.get("end_date", "0517")
        start_date = pd.to_datetime(f"2024-{start_date[:2]}-{start_date[2:]}")
        end_date = pd.to_datetime(f"2024-{end_date[:2]}-{end_date[2:]}")
        self.orders_df = orders_df[
            (orders_df["generate_time"] >= start_date) & (orders_df["generate_time"] <= end_date)
        ].copy()
        self.gap = self.config.get("gap", 60)
        self.max_oder_sku_cnt = self.orders_df["num"].max()
        # 上一次的观测和info
        self.last_info = None
        self.last_obs = None
        # 动作编号
        self.end = 0
        self.robot_offset = 1
        self.shelf_offset = self.n_robots + self.robot_offset
        self.workstations_offset = self.shelf_offset + self.n_shelves
        self.storage_offset = self.workstations_offset + self.n_workstations

        # 环境信息
        self.action_space = gym.spaces.Discrete(self.n_actions)

    def seed(self, seed=None):
        self.np_random, seed = gym.utils.seeding.np_random(seed)
        return [seed]

    def reset(self, *, seed=None, options=None):
        # 重置环境
        if options == "reset_obs":
            self.last_obs = None
        if self.stage != "train" and self.last_obs is not None:
            return self.last_obs, self.last_info
        self.current_seed = -1
        if seed is None:
            seed = next(self.seed_iter)
            self.current_seed = seed
        self.current_seed = seed
        self.seed(seed)
        self.instance_idx += 1
        self.log(f"Reset environment. idx={self.instance_idx}, seed={seed}, stage={self.stage}")

        # 统计量
        self.current_frame = 0
        self.current_time = 0
        self.makespan = 0
        self.distance = 0.0
        self.decision_stage = DecisionStage.ROBOT

        # 事件队列
        self.events_queue = []  # 时间, 事件类型, 实体id, 客体id

        # 机器人动作记录
        self.decision_robot_id = -1  # -1 表示当前还没有选定机器人
        self.robots_action_record = [[] for _ in range(self.n_robots)]  # (完成时间，动作id，完成时机器人位置)

        # 初始化机器人
        self.robots = []
        self.end_robots = 0
        robots = self.layout.get("robots", None)
        assert len(robots) >= self.n_robots, "n_robots wrong."
        for i in range(self.n_robots):
            self.robots.append(
                {"id": i, "coord": tuple(robots[i]), "state": RobotState.IDLE, "shelf": self.n_shelves, "chosed": 0}
            )
        # 初始化storage和货架
        shelves = self.layout.get("shelves", None)
        self.shelves = []
        self.storages = []
        for i in range(self.n_shelves):
            sku_manager = dict(list(shelves[i]["inventory"]))
            self.shelves.append(
                {
                    "id": i,
                    "coord": shelves[i]["coord"],
                    "inventory": sku_manager,
                    "robot": self.n_robots,
                    "storage": i,
                    "tasks": GroupedQueueList(),
                }
            )
            self.storages.append({"id": i, "coord": shelves[i]["coord"], "shelf": i})
        # 初始化工作站
        workstations = self.layout.get("workstations", None)
        self.workstations = []
        for i in range(self.n_workstations):
            self.workstations.append(
                {
                    "id": i,
                    "coord": workstations[i],  # 工作站坐标
                    "orders_set": dict(),  # 分配的订单集合 {order_id: (sku_type, num, finish_time)}
                }
            )
        # 初始订单信息，添加订单事件
        self.orders = []
        num_l = self.config.get("order_num_l", 1)
        num_r = self.config.get("order_num_r", 1)
        total_orders_num = self.np_random.integers(num_l, num_r, endpoint=True)
        start = self.np_random.integers(0, len(self.orders_df) - total_orders_num - 100)
        time_offset = int(self.orders_df.iloc[start]["generate_time"].timestamp())
        oder_id = 0
        for i in range(start, start + total_orders_num + 100):
            appear_time = int(self.orders_df.iloc[i]["generate_time"].timestamp()) - time_offset
            next_appear_time = int(self.orders_df.iloc[i + 1]["generate_time"].timestamp()) - time_offset
            sku_type = int(self.orders_df.iloc[i]["sku_id"])
            num = int(self.orders_df.iloc[i]["num"])
            workstation_id = int(self.orders_df.iloc[i]["station_id"]) - 1
            # 出现时间, 订单id，sku类型, 数量, 工作站id,
            self.orders.append((appear_time, oder_id, sku_type, num, workstation_id))
            heapq.heappush(self.events_queue, (appear_time, Event.ORDER, oder_id, -1))
            oder_id += 1
            if i >= start + total_orders_num and next_appear_time - appear_time > self.gap:
                break
        self.log(f"There are {oder_id} orders in total.")

        self.completed_orders = 0  # 完成的订单数
        self.completed_orders_avg_time = 0.0  # 订单平均总耗时
        self.log_list = []  # 运行日志

        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        if self.stage != "train" and self.last_obs is not None:
            return self.last_obs, self.last_info["reward"], True, False, self.last_info

        reward = 0
        if self.decision_stage == DecisionStage.ROBOT:
            assert (
                action >= self.robot_offset and action < self.robot_offset + self.n_robots
            ), "action error at robot stage"
            self.decision_robot_id = action - self.robot_offset
            assert self.robots[self.decision_robot_id]["chosed"] == 0, "[ROBOT] robot has been chosed"
            robot = self.robots[self.decision_robot_id]
            robot["chosed"] = 1
            self.decision_stage = DecisionStage.POD
            reward = 0

        elif self.decision_stage == DecisionStage.POD:
            assert action == 0 or (
                action >= self.shelf_offset and action < self.shelf_offset + self.n_shelves
            ), "action error at pod stage"
            robot = self.robots[self.decision_robot_id]
            robot_pos_id = encode(robot["coord"][0], robot["coord"][1], self.y_max)
            if action == self.end:
                robot["chosed"] = 0
                robot["state"] = RobotState.END
                self.end_robots += 1
                self.decision_robot_id = -1
                self.decision_stage = DecisionStage.ROBOT
                reward = 0
                self.robots_action_record[self.decision_robot_id].append((self.current_time, action, robot["coord"]))
            else:
                shelf_id = action - self.shelf_offset
                shelf = self.shelves[shelf_id]
                assert not shelf["tasks"].is_empty(), "[POD] shelf has no tasks"
                assert shelf["robot"] == self.n_robots, "[POD] shelf has been chosed"
                storage_id = shelf["storage"]
                storage = self.storages[storage_id]
                shelf_pos_id = encode(shelf["coord"][0], shelf["coord"][1], self.y_max)
                dis = self.distance_matrix[robot_pos_id][shelf_pos_id]  # 机器人到货架距离
                self.distance += dis
                finish_time = self.current_time + dis
                heapq.heappush(
                    self.events_queue, (finish_time, Event.SHELF, self.decision_robot_id, shelf_id)
                )  # 挑选货架事件
                # 更新实体状态
                robot["state"] = RobotState.DELIVER
                robot["coord"] = shelf["coord"]  # 机器人位置提前更新到货架位置
                robot["shelf"] = shelf_id
                shelf["robot"] = self.decision_robot_id
                shelf["storage"] = self.n_storages
                storage["shelf"] = self.n_shelves  # 存储区需要提前清空
                self.decision_stage = DecisionStage.WORKSTATION
                # 计算奖励
                reward = -dis / self.reward_factor
                self.robots_action_record[self.decision_robot_id].append((finish_time, action, shelf["coord"]))

        elif self.decision_stage == DecisionStage.WORKSTATION:
            assert (
                action >= self.workstations_offset and action < self.workstations_offset + self.n_workstations
            ), "action error at workstation stage"
            robot = self.robots[self.decision_robot_id]
            robot_pos = self.robots_action_record[self.decision_robot_id][-1][2]  # 上一次动作完成位置
            robot_pos_id = encode(robot_pos[0], robot_pos[1], self.y_max)
            robot_time = self.robots_action_record[self.decision_robot_id][-1][0]  # 上一次动作完成时间
            workstation_id = action - self.workstations_offset
            workstation = self.workstations[workstation_id]
            workstation_pos_id = encode(workstation["coord"][0], workstation["coord"][1], self.y_max)
            shelf = self.shelves[robot["shelf"]]
            dis = self.distance_matrix[robot_pos_id][workstation_pos_id]
            self.distance += dis
            finish_time = robot_time + dis
            heapq.heappush(self.events_queue, (finish_time, Event.DELIVER, self.decision_robot_id, workstation_id))
            # 更新实体状态
            robot["coord"] = workstation["coord"]  # 机器人位置提前更新到工作站位置
            self.decision_stage = DecisionStage.STORAGE
            # 计算奖励
            reward = -dis / self.reward_factor
            self.robots_action_record[self.decision_robot_id].append((finish_time, action, workstation["coord"]))

        elif self.decision_stage == DecisionStage.STORAGE:
            assert (
                action >= self.storage_offset and action < self.storage_offset + self.n_storages
            ), "action error at storage stage"
            robot = self.robots[self.decision_robot_id]
            robot_pos_id = encode(robot["coord"][0], robot["coord"][1], self.y_max)
            robot_time = self.robots_action_record[self.decision_robot_id][-1][0]  # 上一次动作完成时间
            storage_id = action - self.storage_offset
            storage = self.storages[storage_id]
            assert storage["shelf"] == self.n_shelves, "[STORAGE] storage has shelf"
            storage_pos_id = encode(storage["coord"][0], storage["coord"][1], self.y_max)
            # 计算归还完成时间，添加事件
            dis = self.distance_matrix[robot_pos_id][storage_pos_id]
            self.distance += dis
            finish_time = robot_time + dis
            heapq.heappush(self.events_queue, (finish_time, Event.RETURN, self.decision_robot_id, storage_id))
            # 更新实体状态
            robot["coord"] = storage["coord"]  # 机器人位置提前更新到存储区位置
            # 存储区需要提前更新
            storage["shelf"] = self.robots_action_record[self.decision_robot_id][-1][1] - self.shelf_offset
            self.decision_robot_id = -1
            self.decision_stage = DecisionStage.ROBOT
            # 计算奖励
            reward = -dis / self.reward_factor
            self.robots_action_record[self.decision_robot_id].append((finish_time, action, storage["coord"]))

        obs = self._get_obs()
        info = {
            "done": obs["done"],
            "reward": reward,
            "makespan": self.current_time,
            "distance": self.distance,
            "completed_orders": self.completed_orders,
            "completed_orders_avg_time": self.completed_orders_avg_time,
        }
        if obs["done"]:
            self.last_obs = obs
            self.last_info = info
        return obs, reward, obs["done"], False, info

    def _allocate_pods(self, order):
        """分解订单，分配货架"""
        appear_time, order_id, sku_type, num, workstation_id = order
        workstation_pos_id = encode(
            self.workstations[workstation_id]["coord"][0], self.workstations[workstation_id]["coord"][1], self.y_max
        )
        # sku类型，数量，完成时间，工作站id
        self.workstations[workstation_id]["orders_set"][order_id] = (sku_type, num)
        candidate_shelves = []
        for shelf_id, shelf in enumerate(self.shelves):
            if shelf["inventory"].get(sku_type, 0) > 0:
                shelf_pos_id = encode(shelf["coord"][0], shelf["coord"][1], self.y_max)
                shelf_dist = self.distance_matrix[shelf_pos_id][workstation_pos_id]
                shelf_occupy = len(shelf["tasks"])
                heapq.heappush(candidate_shelves, (shelf_dist + shelf_occupy, shelf_id))

        # 贪婪选择
        while num > 0:
            assert len(candidate_shelves) > 0, "库存不足，无法完成订单"
            _, shelf_id = heapq.heappop(candidate_shelves)
            shelf = self.shelves[shelf_id]
            v = shelf["inventory"][sku_type]
            need = min(v, num)
            num -= need
            shelf["inventory"][sku_type] -= need
            shelf["tasks"].insert(appear_time, workstation_id, (order_id, sku_type, need))

    def _handle_event(self, event):
        """统一处理各种事件"""
        time, event_type, entity_id, obj_id = event
        assert time >= self.current_time, "event time error"
        self.current_time = max(self.current_time, time)

        if event_type == Event.ORDER:  # 订单到达
            self.log(f"Time {self.current_time}: Oder {entity_id} arrives")
            order = self.orders[entity_id]
            self._allocate_pods(order)

        elif event_type == Event.SHELF:  # 机器人到达货架位置，完成取货
            robot = self.robots[entity_id]
            shelf = self.shelves[obj_id]
            self.log(f"Time {self.current_time}: Robot {entity_id} take shelf {obj_id}")
            self.log_list.append(["[pick shelf]", int(self.current_time), entity_id, obj_id])
            # 更新实体状态
            robot["coord"] = shelf["coord"]

        elif event_type == Event.DELIVER:  # 机器人到达工作站，完成交付
            robot = self.robots[entity_id]
            workstation = self.workstations[obj_id]
            shelf = self.shelves[robot["shelf"]]
            self.log(
                f"Time {self.current_time}: Robot {entity_id} arrives at workstation {obj_id}, take shelf {robot['shelf']}"
            )
            # 清理已完成的任务
            tasks = shelf["tasks"].get_group(obj_id, drop=True)
            sku_list = []
            for task in tasks:
                apear_time, workstation_id, (order_id, sku_type, need) = task
                assert workstation_id == obj_id, "任务分配的工作站不匹配"
                # {order_id: (sku_type, num, finish_time)}
                order = workstation["orders_set"].get(order_id, None)
                assert order is not None and order[0] == sku_type, "工作站订单与货架分配任务不匹配"
                self.log(
                    f"Time {self.current_time}: Robot {entity_id} deliver order {order_id} sku {sku_type} need {need} to workstation {obj_id}"
                )
                sku_list.append((sku_type, need))
                if order[1] == need:
                    finish_time = time
                    self.completed_orders += 1
                    self.completed_orders_avg_time = (
                        self.completed_orders_avg_time * ((self.completed_orders - 1) / self.completed_orders)
                        + (finish_time - apear_time) / self.completed_orders
                    )
                    del workstation["orders_set"][order_id]
                    self.log(
                        f"Time {self.current_time}: Finish order {order_id}, total_time={finish_time - apear_time}"
                    )
                elif order[1] > need:
                    workstation["orders_set"][order_id] = (sku_type, order[1] - need)
                else:
                    raise ValueError("配送的订单数量错误")
            self.log_list.append(["[deliver]", int(self.current_time), entity_id, obj_id, sku_list])
            # 更新实体状态
            robot["coord"] = workstation["coord"]
            robot["state"] = RobotState.RETURN
            shelf["coord"] = workstation["coord"]

        elif event_type == Event.RETURN:  # 机器人返回货架位置，完成归还
            robot = self.robots[entity_id]
            storage = self.storages[obj_id]
            shelf = self.shelves[robot["shelf"]]
            self.log(
                f"Time {self.current_time}: Robot {entity_id} arrives at storage {obj_id}, return shelf {robot['shelf']}"
            )
            self.log_list.append(["[return shelf]", int(self.current_time), entity_id, obj_id])
            storage["shelf"] = robot["shelf"]
            robot["coord"] = storage["coord"]
            robot["state"] = RobotState.IDLE
            robot["shelf"] = self.n_shelves
            robot["chosed"] = 0
            shelf["coord"] = storage["coord"]
            shelf["robot"] = self.n_robots
            shelf["storage"] = storage["id"]

    def _get_obs(self):
        available_actions = 0
        if self.decision_stage == DecisionStage.ROBOT:
            # 如果当前没有空余的机器人，则处理事件队列直到完成一个返回事件
            for robot in self.robots:
                if robot["chosed"] == 0 and robot["state"] == RobotState.IDLE:
                    available_actions += 1
            if available_actions == 0:
                while self.events_queue:
                    time, event_type, entity_id, obj_id = heapq.heappop(self.events_queue)
                    self._handle_event((time, event_type, entity_id, obj_id))
                    if event_type == Event.RETURN:
                        while self.events_queue and self.events_queue[0][0] <= self.current_time:
                            event = heapq.heappop(self.events_queue)
                            self._handle_event(event)
                        break

        elif self.decision_stage == DecisionStage.POD:
            # 如果当前没有待分配的货架任务，则处理事件队列直到完成一个订单分配事件
            for shelf in self.shelves:
                if not shelf["tasks"].is_empty() and shelf["robot"] == self.n_robots:
                    available_actions += 1
            if available_actions == 0:
                while self.events_queue:
                    time, event_type, entity_id, obj_id = heapq.heappop(self.events_queue)
                    self._handle_event((time, event_type, entity_id, obj_id))
                    if event_type == Event.ORDER:
                        while self.events_queue and self.events_queue[0][0] <= self.current_time:
                            event = heapq.heappop(self.events_queue)
                            self._handle_event(event)
                        break

        elif self.decision_stage == DecisionStage.STORAGE:
            pass

        obs = {
            "done": self.end_robots == self.n_robots and len(self.events_queue) == 0,
            "robots": self.robots,
            "shelves": self.shelves,
            "storages": self.storages,
            "workstations": self.workstations,
            "global": {
                "decision_robot_id": self.decision_robot_id,
                "decision_stage": self.decision_stage,
                "end": self.end,
                "robot_offset": self.robot_offset,
                "shelf_offset": self.shelf_offset,
                "workstations_offset": self.workstations_offset,
                "storage_offset": self.storage_offset,
                "y_max": self.y_max,
            },
        }
        return obs

    def save_logs(self, save_path="PSMDRL/log.json"):
        with open(os.path.join(save_path), "w") as f:
            json.dump(self.log_list, f)

    def log(self, msg, log_level=LOGLEVEL.INFO):
        if self.print_env_info:
            if log_level == LOGLEVEL.INFO:
                cprint.info(f"[{self.local_rank}] " + msg)
            elif log_level == LOGLEVEL.WARN:
                cprint.warn(f"[{self.local_rank}] " + msg)


def strategy(obs, pod_random=False, workstation_random=False):
    decision_stage = obs["global"]["decision_stage"]
    decision_robot_id = obs["global"]["decision_robot_id"]
    if decision_stage == DecisionStage.ROBOT:
        # 随机空闲机器人
        # avaliable_robots = []
        for robot in obs["robots"]:
            if robot["chosed"] == 0 and robot["state"] == RobotState.IDLE:
                return robot["id"] + obs["global"]["robot_offset"]

    elif decision_stage == DecisionStage.POD:
        robot = obs["robots"][decision_robot_id]
        # 选择离机器人最近的有任务的货架
        robot_pos_id = encode(robot["coord"][0], robot["coord"][1], obs["global"]["y_max"])
        dis_min = 1e9
        target_shelf_id = -1
        candidate_shelves = []
        for shelf in obs["shelves"]:
            if not shelf["tasks"].is_empty() and shelf["robot"] == len(obs["robots"]):
                candidate_shelves.append(shelf)
                shelf_pos_id = encode(shelf["coord"][0], shelf["coord"][1], obs["global"]["y_max"])
                dis = distance_matrix[robot_pos_id][shelf_pos_id]
                if dis < dis_min:
                    dis_min = dis
                    target_shelf_id = shelf["id"]
        if pod_random and len(candidate_shelves) > 0:
            target_shelf_id = random.choice(candidate_shelves)["id"]
        return 0 if target_shelf_id == -1 else target_shelf_id + obs["global"]["shelf_offset"]

    elif decision_stage == DecisionStage.WORKSTATION:
        robot = obs["robots"][decision_robot_id]
        shelf = obs["shelves"][robot["shelf"]]
        # 选择离货架最近的工作站
        robot_pos_id = encode(robot["coord"][0], robot["coord"][1], obs["global"]["y_max"])
        dis_min = 1e9
        target_workstation_id = -1
        candidate_workstations = shelf["tasks"].list_group()
        for workstation_id in shelf["tasks"].list_group():
            workstation = obs["workstations"][workstation_id]
            workstation_pos_id = encode(workstation["coord"][0], workstation["coord"][1], obs["global"]["y_max"])
            dis = distance_matrix[robot_pos_id][workstation_pos_id]
            if dis < dis_min:
                dis_min = dis
                target_workstation_id = workstation_id
        if workstation_random and len(candidate_workstations) > 0:
            target_workstation_id = random.choice(candidate_workstations)
        assert target_workstation_id != -1, "no workstation found"
        return target_workstation_id + obs["global"]["workstations_offset"]

    elif decision_stage == DecisionStage.STORAGE:
        robot = obs["robots"][decision_robot_id]
        shelf = obs["shelves"][robot["shelf"]]
        # 选择离货架最近的存储区
        robot_pos_id = encode(robot["coord"][0], robot["coord"][1], obs["global"]["y_max"])
        dis_min = 1e9
        target_storage_id = -1
        for storage in obs["storages"]:
            if storage["shelf"] == len(obs["shelves"]):
                storage_pos_id = encode(storage["coord"][0], storage["coord"][1], obs["global"]["y_max"])
                dis = distance_matrix[robot_pos_id][storage_pos_id]
                if dis < dis_min:
                    dis_min = dis
                    target_storage_id = storage["id"]
        assert target_storage_id != -1, "no storage found"
        return target_storage_id + obs["global"]["storage_offset"]


if __name__ == "__main__":
    layout = load_layout("geekplus_51")
    distance_matrix = preprocess_shortest_paths(layout, "geekplus_51")
    config = {
        "print_env_info": False,
        "seed_l": 0,
        "seed_r": 99,
        "layout": "geekplus_51",
        "max_len": 1000,
        "stage": "valid",
        "reward_factor": 1000,
        "distance_matrix": distance_matrix,
        "start_date": "0508",
        "end_date": "0518",
        "gap": 60,
        "threshold": 51,
        "order_num_l": 200,
        "order_num_r": 300,
        "n_robots": 50,
        "local_rank": 0,
    }
    env = PSMDRLEnv(config)
    strategy_config = {
        "pod_random": True,
        "workstation_random": True,
    }

    obs, _ = env.reset()
    makespan_list = []
    distance_list = []
    completed_orders_avg_time_list = []

    for seed in range(0, 100):
        obs, _ = env.reset(seed=seed, options="reset_obs")
        done = False
        while not done:
            action = strategy(obs, **strategy_config)
            obs, reward, done, _, info = env.step(action)
        makespan_list.append(info["makespan"])
        distance_list.append(info["distance"])
        completed_orders_avg_time_list.append(info["completed_orders_avg_time"])
        print(
            f"seed={seed}, makespan={info['makespan']}, distance={info['distance']:.1f}, completed_orders={info['completed_orders']}, completed_orders_avg_time={info['completed_orders_avg_time']:.1f}"
        )

    # 输出统计结果
    print("\n========================================")
    print(
        f"configuration: pod_random={strategy_config['pod_random']}, workstation_random={strategy_config['workstation_random']}"
    )
    print(f"makespan: mean={np.mean(makespan_list):.6f}, std={np.std(makespan_list):.6f}")
    print(f"distance: mean={np.mean(distance_list):.6f}, std={np.std(distance_list):.6f}")
    print(
        f"completed_orders_avg_time: mean={np.mean(completed_orders_avg_time_list):.6f}, std={np.std(completed_orders_avg_time_list):.6f}"
    )
    print("========================================")
