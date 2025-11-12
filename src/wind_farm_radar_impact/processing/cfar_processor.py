# src/wind_farm_radar_impact/processing/cfar_processor.py
from .base_processor import BaseProcessor
import numpy as np
from scipy import ndimage
from typing import Dict, Any, List

class CFARProcessor(BaseProcessor):
    """CFAR目标检测处理器"""
    
    def process(self, range_axis: np.ndarray, doppler_axis: np.ndarray, 
                rd_map: np.ndarray) -> Dict[str, Any]:
        """执行CFAR目标检测"""
        config = self.config_manager.get('processing.cfar')
        
        # CFAR检测
        detection_map = self._cfar_detection(
            rd_map, 
            config['guard_cells'],
            config['training_cells'],
            config['threshold_factor']
        )
        
        # 目标参数估计
        target_info = self._estimate_target_parameters(
            range_axis, doppler_axis, rd_map, detection_map
        )
        
        return {
            'detection_map': detection_map,
            'targets': target_info['targets'],
            'num_targets': target_info['num_targets']
        }
    
    def _cfar_detection(self, rd_map: np.ndarray, guard_cells: int, 
                       training_cells: int, threshold_factor: float) -> np.ndarray:
        """CFAR检测算法"""
        # 转换为线性功率
        power_map = 10**(rd_map / 10)
        detection_map = np.zeros_like(power_map, dtype=bool)
        
        rows, cols = power_map.shape
        
        for i in range(rows):
            for j in range(cols):
                training_power = self._collect_training_cells(
                    power_map, i, j, guard_cells, training_cells, rows, cols
                )
                
                if training_power:
                    noise_estimate = np.mean(training_power)
                    threshold = threshold_factor * noise_estimate
                    
                    if power_map[i, j] > threshold:
                        detection_map[i, j] = True
        
        return detection_map
    
    def _collect_training_cells(self, power_map, i, j, guard_cells, training_cells, rows, cols):
        """收集训练单元"""
        training_power = []
        
        # 行方向训练单元
        for k in range(-training_cells-guard_cells, -guard_cells):
            if 0 <= i+k < rows:
                training_power.append(power_map[i+k, j])
        for k in range(guard_cells+1, guard_cells+training_cells+1):
            if 0 <= i+k < rows:
                training_power.append(power_map[i+k, j])
        
        # 列方向训练单元
        for k in range(-training_cells-guard_cells, -guard_cells):
            if 0 <= j+k < cols:
                training_power.append(power_map[i, j+k])
        for k in range(guard_cells+1, guard_cells+training_cells+1):
            if 0 <= j+k < cols:
                training_power.append(power_map[i, j+k])
        
        return training_power
    
    def _estimate_target_parameters(self, range_axis, doppler_axis, rd_map, detection_map):
        """估计目标参数"""
        labeled_array, num_features = ndimage.label(detection_map)
        targets = []
        
        for i in range(1, num_features + 1):
            target_pixels = np.where(labeled_array == i)
            
            if len(target_pixels[0]) > 0:
                weights = rd_map[target_pixels]
                range_centroid = np.average(range_axis[target_pixels[1]], weights=weights)
                doppler_centroid = np.average(doppler_axis[target_pixels[0]], weights=weights)
                peak_power = np.max(weights)
                
                targets.append({
                    'range': range_centroid,
                    'velocity': doppler_centroid,
                    'peak_power': peak_power,
                    'pixel_count': len(target_pixels[0])
                })
        
        return {
            'num_targets': num_features,
            'targets': sorted(targets, key=lambda x: x['peak_power'], reverse=True)
        }