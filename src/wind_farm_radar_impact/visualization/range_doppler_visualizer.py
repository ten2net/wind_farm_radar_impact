# src/wind_farm_radar_impact/visualization/range_doppler_visualizer.py
from typing import Any, Dict
from .base_visualizer import BaseVisualizer
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import numpy as np

class RangeDopplerVisualizer(BaseVisualizer):
    """距离多普勒图可视化器"""
    
    def visualize(self, data: Dict[str, Any], **kwargs) -> go.Figure:
        """可视化距离多普勒图"""
        range_axis = data['range_axis']
        doppler_axis = data['doppler_axis']
        rd_map_db = data['rd_map_db']
        
        # 动态范围设置
        dynamic_range = kwargs.get('dynamic_range', 60)
        max_power = np.max(rd_map_db)
        min_power = max_power - dynamic_range
        
        # 创建子图
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"colspan": 2}, None],
                   [{"type": "scatter"}, {"type": "scatter"}]],
            subplot_titles=("距离多普勒图", "距离剖面", "多普勒剖面"),
            vertical_spacing=0.1,
            row_heights=[0.7, 0.3]
        )
        
        # 距离多普勒图
        fig.add_trace(
            go.Heatmap(
                x=range_axis,
                y=doppler_axis,
                z=rd_map_db,
                zmin=min_power,
                zmax=max_power,
                colorscale="Jet",
                colorbar=dict(title="功率 (dB)"),
                hovertemplate="距离: %{x:.2f} m<br>速度: %{y:.2f} m/s<br>功率: %{z:.1f} dB<br>"
            ),
            row=1, col=1
        )
        
        # 距离剖面
        max_doppler_idx = np.argmax(np.max(rd_map_db, axis=0))
        range_profile = rd_map_db[:, max_doppler_idx]
        
        fig.add_trace(
            go.Scatter(
                x=range_axis,
                y=range_profile,
                mode='lines',
                line=dict(color='blue'),
                name="距离剖面"
            ),
            row=2, col=1
        )
        
        # 多普勒剖面
        max_range_idx = np.argmax(np.max(rd_map_db, axis=1))
        doppler_profile = rd_map_db[max_range_idx, :]
        
        fig.add_trace(
            go.Scatter(
                x=doppler_axis,
                y=doppler_profile,
                mode='lines',
                line=dict(color='red'),
                name="多普勒剖面"
            ),
            row=2, col=2
        )
        
        # 更新布局
        fig.update_layout(
            title="距离多普勒图分析",
            height=kwargs.get('height', 600),
            width=kwargs.get('width', 1000),
            showlegend=False
        )
        
        # 更新坐标轴标签
        fig.update_xaxes(title_text="距离 (m)", row=1, col=1)
        fig.update_yaxes(title_text="速度 (m/s)", row=1, col=1)
        fig.update_xaxes(title_text="距离 (m)", row=2, col=1)
        fig.update_yaxes(title_text="功率 (dB)", row=2, col=1)
        fig.update_xaxes(title_text="速度 (m/s)", row=2, col=2)
        fig.update_yaxes(title_text="功率 (dB)", row=2, col=2)
        
        return fig