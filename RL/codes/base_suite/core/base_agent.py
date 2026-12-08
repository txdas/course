from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    """所有章节智能体的统一抽象基类。"""

    @abstractmethod
    def select_action(self, obs: Any, training: bool = True) -> Any:
        """根据当前观测选择动作。

        training=True 时开启探索；training=False 时执行确定性策略。
        """

    @abstractmethod
    def update(self, batch: Dict[str, Any]) -> Dict[str, float]:
        """基于一批数据更新模型，返回本次更新的标量统计指标。"""

    def save(self, path: str) -> None:
        """可选：保存 Q 表或模型权重。"""
        raise NotImplementedError(f"{type(self).__name__} 未实现 save()")

    def load(self, path: str) -> None:
        """可选：加载 Q 表或模型权重。"""
        raise NotImplementedError(f"{type(self).__name__} 未实现 load()")
