# src/wind_farm_radar_impact/visualization/animation_visualizer.py
from typing import Any, Dict
from .base_visualizer import BaseVisualizer
import plotly.graph_objs as go
import numpy as np
import imageio
from tqdm import tqdm

class AnimationVisualizer(BaseVisualizer):
    """动画可视化器"""
    
    def visualize(self, data: Dict[str, Any], **kwargs) -> None:
        """创建旋转动画GIF"""
        v_matrix = data['vertices']
        f_matrix = data['faces']
        location = data['location']
        
        # 生成旋转帧
        duration = kwargs.get('duration', 5)
        fps = kwargs.get('fps', 10)
        n_frames = duration * fps
        rotation_angles = np.linspace(0, 2*np.pi, n_frames)
        
        frames = []
        
        print("生成旋转动画帧...")
        for angle in tqdm(rotation_angles):
            # 旋转顶点
            rotation_matrix = np.array([
                [np.cos(angle), 0, np.sin(angle)],
                [0, 1, 0],
                [-np.sin(angle), 0, np.cos(angle)]
            ])
            
            v_rotated = v_matrix @ rotation_matrix.T
            
            fig = go.Figure()
            fig.add_trace(
                go.Mesh3d(
                    x=v_rotated[:, 0] + location[0],
                    y=v_rotated[:, 1] + location[1],
                    z=v_rotated[:, 2] + location[2],
                    i=f_matrix[:, 0],
                    j=f_matrix[:, 1],
                    k=f_matrix[:, 2],
                    intensity=v_rotated[:, 2],
                    colorscale="Viridis",
                )
            )
            
            fig.update_layout(
                title=f"风机旋转动画 (角度: {np.degrees(angle):.1f}°)",
                scene=dict(
                    xaxis_title="X (m)",
                    yaxis_title="Y (m)",
                    zaxis_title="Z (m)",
                    aspectmode="data",
                    camera=dict(eye=dict(x=2, y=2, z=2))
                ),
                width=600,
                height=400
            )
            
            # 转换为图像字节
            img_bytes = fig.to_image(format="png", scale=2)
            frames.append(imageio.imread(img_bytes))
        
        # 保存GIF
        output_path = kwargs.get('output_path', 'turbine_animation.gif')
        imageio.mimsave(output_path, frames, duration=1000/fps)
        print(f"动画GIF已保存至: {output_path}")

    def save(self, fig, filepath, **kwargs):
        """重写save方法 - 动画可视化器不需要此方法"""
        pass