# src/wind_farm_radar_impact/visualization/model_visualizer.py
from typing import Any, Dict
from .base_visualizer import BaseVisualizer
import plotly.graph_objs as go
import numpy as np

class ModelVisualizer(BaseVisualizer):
    """3D模型可视化器"""
    
    def visualize(self, data: Dict[str, Any], **kwargs) -> go.Figure:
        """可视化3D模型"""
        v_matrix = data['vertices']
        f_matrix = data['faces']
        
        fig = go.Figure()
        fig.add_trace(
            go.Mesh3d(
                x=v_matrix[:, 0],
                y=v_matrix[:, 1],
                z=v_matrix[:, 2],
                i=f_matrix[:, 0],
                j=f_matrix[:, 1],
                k=f_matrix[:, 2],
                intensity=v_matrix[:, 2],
                colorscale="Viridis",
                name="Turbine"
            )
        )
        
        fig.update_layout(
            title="风机3D模型",
            scene=dict(
                xaxis_title="X (m)",
                yaxis_title="Y (m)", 
                zaxis_title="Z (m)",
                aspectmode="data"
            ),
            width=kwargs.get('width', 800),
            height=kwargs.get('height', 600)
        )
        
        return fig