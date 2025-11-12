# src/wind_farm_radar_impact/processing/base_processor.py
from abc import ABC, abstractmethod
from typing import Any, Dict
import numpy as np

class BaseProcessor(ABC):
    """信号处理器基类"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
    
    @abstractmethod
    def process(self, *args, **kwargs) -> Dict[str, Any]:
        """处理信号"""
        pass
    
    def validate_input(self, data: np.ndarray, expected_dims: int):
        """验证输入数据"""
        if data is None:
            raise ValueError("输入数据不能为None")
        if data.ndim != expected_dims:
            raise ValueError(f"期望{expected_dims}维数据，实际得到{data.ndim}维")