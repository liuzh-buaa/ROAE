import collections

import numpy as np
from bitarray import bitarray


class SkuManager:
    """
    一个用于维护 (sku, num) 二元组的数据结构。

    该数据结构使用字典作为底层实现，以保证各项操作的最低时间复杂度。
    - 插入/更新: O(1) 平均时间复杂度
    - 获取内容: O(n)
    - 削减共同库存: O(min(n, m)) 平均时间复杂度
    """

    def __init__(self, max_len, n_sku_types, initial_data=None):
        """
        初始化 SkuManager。

        Args:
            initial_data (list[tuple], optional): 用于初始化的 (sku, num) 元组列表。默认为 None。
        """
        self._data = collections.defaultdict(int)
        self.max_len = max_len
        self.n_sku_types = n_sku_types
        self.bitset = bitarray(self.n_sku_types + 5)
        self.bitset.setall(0)
        if initial_data is not None:
            assert isinstance(initial_data, list)
            self._data = dict(list(initial_data))
            for k in self._data.keys():
                self.bitset[k] = 1

    def add(self, sku, num: int):
        """
        操作 1: 插入或合并一个二元组。

        如果 sku 已存在，则将其 num 与传入的 num 相加。
        如果 sku 不存在，则直接插入。

        时间复杂度: O(1) 平均情况

        Args:
            sku: 商品的唯一标识符。
            num (int): 数量。
        """
        if num == 0:
            raise ValueError("num != 0")

        self._data[sku] += num
        if num > 0 and self._data[sku] == num:
            self.bitset[sku] = 1
        if num < 0 and self._data[sku] == 0:
            self.bitset[sku] ^= 1
            del self._data[sku]

    def get_obs(self, rl=False):
        """
        操作 3: 获取数据结构的所有内容。

        时间复杂度: O(n)，其中 n 是数据结构中唯一 sku 的数量。
        """
        result = np.array(list(self._data.items()))
        if result.shape[0] == 0:
            result = np.zeros((self.max_len, 2), dtype=np.int32)
            if rl:
                result[0][0] = self.n_sku_types
                result[0][1] = 1
            return result
        pad = np.zeros((self.max_len - result.shape[0], 2), dtype=np.int32)
        return np.append(result, pad, axis=0)

    def empty(self):
        return not self._data

    def __len__(self):
        """返回唯一 sku 的数量"""
        return len(self._data)

    def __repr__(self):
        """提供一个清晰的字符串表示形式"""
        return f"SkuManager({self._data.items()})"

    def __getitem__(self, key):
        """获取键对应的值"""
        return self._data.get(key, 0)

    def __setitem__(self, key, value):
        """设置键值对"""
        self._data[key] = value

    def __delitem__(self, key):
        """删除键值对"""
        if key in self._data:
            del self._data[key]
        else:
            raise KeyError(f"键 '{key}' 不存在")

    def items(self):
        """返回 dict_items，支持 for k, v in sku_manager.items()."""
        return self._data.items()

    def keys(self):
        """返回 keys 视图，支持 for k in sku_manager.keys()."""
        return self._data.keys()

    def values(self):
        """返回 values 视图。"""
        return self._data.values()

    def __iter__(self):
        """迭代器，默认迭代键（与 dict 一致），支持 for k in sku_manager。"""
        return iter(self._data)

    def __contains__(self, key):
        """支持 `key in sku_manager` 检查。"""
        return key in self._data

    def get(self, key, default=None):
        """与 dict.get 行为一致。"""
        return self._data.get(key, default)

    @staticmethod
    def reduce_common(manager1: "SkuManager", manager2: "SkuManager", modify=True):
        """
        操作 2: 对比两个 SkuManager 实例并进行削减。

        找到在两个实例中都存在的 sku，统计两者 num 的最小值。
        然后，两个实例中对应 sku 的 num 都减去这个最小值。
        最后，删除所有 num 变为 0 的二元组。

        时间复杂度: O(min(len(manager1), len(manager2))) 平均情况

        Args:
            manager1 (SkuManager): 第一个数据结构实例。
            manager2 (SkuManager): 第二个数据结构实例。
        """
        swap = False
        # 为了效率，遍历较小的字典
        if len(manager1) > len(manager2):
            swap = True
            manager1, manager2 = manager2, manager1  # 交换，确保 manager1 是较小的

        skus_to_remove_m1 = []
        skus_to_remove_m2 = []
        result = []
        total = 0

        # 遍历较小字典的键
        for sku in manager1._data:
            # 如果在另一个字典中也存在
            if sku in manager2._data:
                min_val = min(manager1._data[sku], manager2._data[sku])
                total += min_val

                if modify:
                    # 在两个实例中都减去最小值
                    manager1._data[sku] -= min_val
                    manager2._data[sku] -= min_val

                    # 记录 num 变为 0 的 sku
                    if manager1._data[sku] == 0:
                        skus_to_remove_m1.append(sku)
                    if manager2._data[sku] == 0:
                        skus_to_remove_m2.append(sku)
                result.append((sku, min_val))

        if modify:
            # 清理 num 为 0 的条目
            for sku in skus_to_remove_m1:
                del manager1._data[sku]
                manager1.bitset[sku] ^= 1
            for sku in skus_to_remove_m2:
                del manager2._data[sku]
                manager2.bitset[sku] ^= 1

        if swap:
            manager1, manager2 = manager2, manager1  # 交换
            skus_to_remove_m1, skus_to_remove_m2 = skus_to_remove_m2, skus_to_remove_m1

        return result, total, skus_to_remove_m1, skus_to_remove_m2

    @staticmethod
    def has_common(manager1: "SkuManager", manager2: "SkuManager"):
        """
        操作 3: 对比两个 SkuManager 实例是否有交集。

        Args:
            manager1 (SkuManager): 第一个数据结构实例。
            manager2 (SkuManager): 第二个数据结构实例。
        """
        return (manager1.bitset & manager2.bitset).any()
