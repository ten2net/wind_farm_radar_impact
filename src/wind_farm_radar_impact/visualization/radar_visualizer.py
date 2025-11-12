import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any

class RadarVisualizer:
    """雷达可视化器"""
    
    def __init__(self):
        self.fig = None
        self.ax = None
    
    def plot_radar_scenario(self, wind_farm_manager, target_manager, current_time: float):
        """绘制雷达场景"""
        self.fig, self.ax = plt.subplots(figsize=(12, 8))
        
        # 绘制风机位置
        turbines = wind_farm_manager.turbines
        turbine_x = [t['location_enu'][0] for t in turbines]
        turbine_y = [t['location_enu'][1] for t in turbines]
        
        self.ax.scatter(turbine_x, turbine_y, s=100, c='red', marker='^', label='Wind Turbines')
        
        # 绘制目标位置
        targets_state = target_manager.get_targets_at_time(current_time)
        for target_type in ['airborne', 'surface']:
            if target_type in targets_state:
                target_x = [t['current_position'][0] for t in targets_state[target_type]]
                target_y = [t['current_position'][1] for t in targets_state[target_type]]
                self.ax.scatter(target_x, target_y, s=50, label=f'{target_type} targets')
        
        self.ax.set_xlabel('East (m)')
        self.ax.set_ylabel('North (m)')
        self.ax.set_title(f'Radar Scenario at Time: {current_time}s')
        self.ax.legend()
        self.ax.grid(True)
        self.ax.set_aspect('equal')
        
        return self.fig
    
    def plot_detection_results(self, detection_results: List[Dict[str, Any]]):
        """绘制检测结果"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 绘制检测数量随时间变化
        detection_counts = [len(result.get('associated_detections', [])) 
                           for result in detection_results]
        times = [result.get('time', 0) for result in detection_results]
        
        ax1.plot(times, detection_counts, 'b-', linewidth=2)
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Number of Detections')
        ax1.set_title('Detection Count vs Time')
        ax1.grid(True)
        
        # 绘制检测阈值
        thresholds = [result.get('detection_threshold', 0) for result in detection_results]
        ax2.plot(times, thresholds, 'r-', linewidth=2)
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Detection Threshold (dB)')
        ax2.set_title('Detection Threshold vs Time')
        ax2.grid(True)
        
        plt.tight_layout()
        return fig

class SignalVisualizer:
    """信号可视化器"""
    
    def plot_range_doppler(self, range_doppler_db: np.ndarray, time_step: int = 0):
        """绘制距离-多普勒图"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if range_doppler_db.ndim == 3:
            data = range_doppler_db[0]  # 取第一个通道
        else:
            data = range_doppler_db
        
        im = ax.imshow(data, aspect='auto', cmap='jet', 
                      extent=[0, data.shape[1], 0, data.shape[0]]) # type: ignore
        ax.set_xlabel('Range Bin')
        ax.set_ylabel('Doppler Bin')
        ax.set_title(f'Range-Doppler Map (Time Step: {time_step})')
        plt.colorbar(im, ax=ax, label='Power (dB)')
        
        return fig
    
    def plot_cfar_detections(self, range_doppler_db: np.ndarray, 
                           cfar_detections: Dict[str, Any]):
        """绘制CFAR检测结果"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        if range_doppler_db.ndim == 3:
            data = range_doppler_db[0]
        else:
            data = range_doppler_db
        
        # 原始距离-多普勒图
        im1 = ax1.imshow(data, aspect='auto', cmap='jet')
        ax1.set_title('Original Range-Doppler Map')
        ax1.set_xlabel('Range Bin')
        ax1.set_ylabel('Doppler Bin')
        plt.colorbar(im1, ax=ax1)
        
        # CFAR检测结果
        im2 = ax2.imshow(data, aspect='auto', cmap='jet')
        detections = cfar_detections.get('detections', (np.array([]), np.array([])))
        if len(detections) == 2 and len(detections[0]) > 0:
            ax2.scatter(detections[1], detections[0], c='red', s=10, marker='x', label='Detections')
        ax2.set_title('CFAR Detections')
        ax2.set_xlabel('Range Bin')
        ax2.set_ylabel('Doppler Bin')
        ax2.legend()
        plt.colorbar(im2, ax=ax2)
        
        plt.tight_layout()
        return fig

class PerformancePlotter:
    """性能绘图器"""
    
    def plot_performance_metrics(self, performance_metrics: Dict[str, Any]):
        """绘制性能指标"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        metrics_to_plot = [
            ('average_processing_time', 'Average Processing Time (s)', 'blue'),
            ('total_detections', 'Total Detections', 'green'),
            ('average_detections_per_timestep', 'Avg Detections/Timestep', 'orange'),
            ('max_processing_time', 'Max Processing Time (s)', 'red')
        ]
        
        for i, (metric, title, color) in enumerate(metrics_to_plot):
            if metric in performance_metrics:
                axes[i].bar([0], [performance_metrics[metric]], color=color)
                axes[i].set_title(title)
                axes[i].set_ylabel('Value')
                axes[i].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        
        plt.tight_layout()
        return fig