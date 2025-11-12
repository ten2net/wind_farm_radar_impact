# src/wind_farm_radar_impact/visualization/signal_visualizer.py
from typing import Any, Dict
from .base_visualizer import BaseVisualizer
import plotly.graph_objs as go
from plotly.subplots import make_subplots
import numpy as np

class SignalVisualizer(BaseVisualizer):
    """信号可视化器"""
    
    def visualize(self, data: Dict[str, Any], **kwargs) -> go.Figure:
        """可视化I/Q信号"""
        baseband_data = data['baseband_data']
        timestamp = data['timestamp']
        
        # 只显示前几个脉冲
        num_pulses_to_show = min(5, baseband_data.shape[1])
        
        fig = make_subplots(
            rows=num_pulses_to_show, cols=1,
            subplot_titles=[f"脉冲 {i+1}" for i in range(num_pulses_to_show)]
        )
        
        for pulse_idx in range(num_pulses_to_show):
            fig.add_trace(
                go.Scatter(
                    x=timestamp[0, pulse_idx, :],
                    y=np.real(baseband_data[0, pulse_idx, :]),
                    name=f"I-脉冲{pulse_idx+1}",
                    line=dict(color='blue'),
                    showlegend=(pulse_idx == 0)
                ),
                row=pulse_idx+1, col=1
            )
            fig.add_trace(
                go.Scatter(
                    x=timestamp[0, pulse_idx, :],
                    y=np.imag(baseband_data[0, pulse_idx, :]),
                    name=f"Q-脉冲{pulse_idx+1}", 
                    line=dict(color='red'),
                    showlegend=(pulse_idx == 0)
                ),
                row=pulse_idx+1, col=1
            )
            
            fig.update_xaxes(title_text="时间 (s)", row=pulse_idx+1, col=1)
            fig.update_yaxes(title_text="幅度 (V)", row=pulse_idx+1, col=1)

        fig.update_layout(
            title="I/Q基带信号（前几个脉冲）",
            height=300 * num_pulses_to_show,
            width=kwargs.get('width', 1000)
        )
        
        return fig