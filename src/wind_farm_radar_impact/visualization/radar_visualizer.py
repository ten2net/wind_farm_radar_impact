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
        if turbines:
            turbine_x = [t['location_enu'][0] for t in turbines]
            turbine_y = [t['location_enu'][1] for t in turbines]
            self.ax.scatter(turbine_x, turbine_y, s=100, c='red', marker='^', label='Wind Turbines')
        
        # 绘制目标位置
        targets_state = target_manager.get_targets_at_time(current_time)
        has_targets = False
        
        for target_type in ['airborne', 'surface']:
            if target_type in targets_state and targets_state[target_type]:
                target_x = [t['current_position'][0] for t in targets_state[target_type]]
                target_y = [t['current_position'][1] for t in targets_state[target_type]]
                self.ax.scatter(target_x, target_y, s=50, label=f'{target_type} targets')
                has_targets = True
        
        self.ax.set_xlabel('East (m)')
        self.ax.set_ylabel('North (m)')
        self.ax.set_title(f'Radar Scenario at Time: {current_time}s')
        
        # 只有在有图例项时才显示图例
        if turbines or has_targets:
            self.ax.legend()
            
        self.ax.grid(True)
        self.ax.set_aspect('equal')
        
        return self.fig
    
    def plot_detection_results(self, detection_results: List[Dict[str, Any]]):
        """绘制检测结果"""
        if not detection_results:
            print("警告: 无检测结果可绘制")
            return None
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 绘制检测数量随时间变化
        detection_counts = []
        times = []
        
        for result in detection_results:
            if 'detections' in result:
                detections = result['detections']
                if 'associated_detections' in detections:
                    detection_counts.append(len(detections['associated_detections']))
                else:
                    detection_counts.append(0)
            else:
                detection_counts.append(0)
                
            times.append(result.get('time', 0))
        
        if detection_counts and times:
            ax1.plot(times, detection_counts, 'b-', linewidth=2)
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Number of Detections')
            ax1.set_title('Detection Count vs Time')
            ax1.grid(True)
        
        # 绘制检测阈值
        thresholds = []
        for result in detection_results:
            if 'detections' in result and 'detection_threshold' in result['detections']:
                thresholds.append(result['detections']['detection_threshold'])
            else:
                thresholds.append(0)
        
        if thresholds and times:
            ax2.plot(times, thresholds, 'r-', linewidth=2)
            ax2.set_xlabel('Time (s)')
            ax2.set_ylabel('Detection Threshold (dB)')
            ax2.set_title('Detection Threshold vs Time')
            ax2.grid(True)
        
        plt.tight_layout()
        return fig
