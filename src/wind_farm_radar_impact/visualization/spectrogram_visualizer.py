# src/wind_farm_radar_impact/visualization/spectrogram_visualizer.py
from typing import Any, Dict
from .base_visualizer import BaseVisualizer
import plotly.graph_objs as go

class SpectrogramVisualizer(BaseVisualizer):
    """频谱图可视化器"""
    
    def visualize(self, data: Dict[str, Any], **kwargs) -> go.Figure:
        """可视化频谱图"""
        frequencies = data['frequencies']
        time = data['time']
        spectrogram_db = data['spectrogram_db']
        
        fig = go.Figure()
        fig.add_trace(
            go.Heatmap(
                z=spectrogram_db,
                x=time,
                y=frequencies,
                colorscale="Jet",
                colorbar=dict(title="功率 (dB)")
            )
        )

        fig.update_layout(
            title="短时傅里叶变换频谱图",
            yaxis=dict(title="多普勒频率 (Hz)"),
            xaxis=dict(title="时间 (s)"),
            width=kwargs.get('width', 1000),
            height=kwargs.get('height', 500)
        )
        
        return fig