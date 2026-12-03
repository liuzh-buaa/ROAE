import torch
import collections
import numpy as np
from enum import Enum, IntEnum, unique
from sortedcontainers import SortedList


@unique
class LOGLEVEL(Enum):
    INFO = 0
    WARN = 1


@unique
class RobotState(Enum):
    IDLE = 0
    DELIVER = 1
    RETURN = 2
    END = 3


@unique
class Event(IntEnum):
    ORDER = 0
    SHELF = 1
    DELIVER = 2
    RETURN = 3
    DONE = 4


@unique
class DecisionStage(IntEnum):
    ROBOT = 0
    POD = 1
    WORKSTATION = 2
    STORAGE = 3


class env_attr:
    max_frame = 20000


class GroupedQueueList:
    """存储多元组 (x,y,z)，x用于排序，y用于分组，z表示内容"""

    def __init__(self):
        self.sorted_list = SortedList(key=lambda t: t[0])  # t = (x, y, z)
        self.y_mapping = dict()

    def insert(self, x, y, z):
        tuple_obj = (x, y, z)
        self.sorted_list.add(tuple_obj)

        if y not in self.y_mapping:
            self.y_mapping[y] = list()
        self.y_mapping[y].append(tuple_obj)

    def pop_head_group(self, drop=False):
        """取出队首元素及所有同y元素"""
        if self.is_empty():
            raise IndexError("pop from empty GroupedQueueList")

        head = self.sorted_list[0]
        _, target_y, _ = head
        target_y_group = self.y_mapping.get(target_y, list()).copy()

        if drop:
            for t in target_y_group:
                self.sorted_list.discard(t)
            del self.y_mapping[target_y]

        return head, target_y_group

    def get_group(self, y, drop=False):
        """取出所有同y元素"""
        target_y_group = self.y_mapping.get(y, list()).copy()
        if drop:
            for t in target_y_group:
                self.sorted_list.discard(t)
            del self.y_mapping[y]
        return target_y_group

    def list_group(self):
        """返回所有分组的列表"""
        return list(self.y_mapping.keys())

    def is_empty(self):
        return len(self.sorted_list) == 0

    def __len__(self):
        return len(self.sorted_list)

    def __repr__(self):
        return repr(self.sorted_list)


def dict_to_tensor(d, device=None, dtype=None):
    if isinstance(d, dict):
        return {key: dict_to_tensor(value, device=device, dtype=dtype) for key, value in d.items()}
    elif isinstance(d, (list, tuple)):
        tensor = torch.from_numpy(np.array(d))
    elif isinstance(d, np.ndarray):
        tensor = torch.from_numpy(d)
    else:
        return d

    if device is not None:
        tensor = tensor.to(device)
    if dtype is not None:
        tensor = tensor.to(dtype)

    return tensor
