# src/wind_farm_radar_impact/visualization/base_visualizer.py
from abc import ABC, abstractmethod
import plotly.graph_objs as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional

class BaseVisualizer(ABC):
    """可视化器基类"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
    
    @abstractmethod
    def visualize(self, data: Dict[str, Any], **kwargs) -> go.Figure | None:
        """创建可视化图表"""
        pass
    
    def save(self, fig: go.Figure, filepath: str, **kwargs):
        """保存图表到文件"""
        fig.write_image(filepath, **kwargs)
    
    def show(self, fig: go.Figure):
        """显示图表"""
        fig.show()