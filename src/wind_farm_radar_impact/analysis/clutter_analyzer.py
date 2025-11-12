import numpy as np
from typing import Dict, Any

class ClutterAnalyzer:
    """杂波分析器"""
    
    def analyze(self, signal_result: Dict[str, Any]) -> Dict[str, Any]:
        """分析杂波特性"""
        if 'range_doppler_db' in signal_result:
            rd_map = signal_result['range_doppler_db']
            return {
                'mean_power': float(np.median(rd_map)),
                'std_power': float(np.std(rd_map)),
                'max_power': float(np.max(rd_map)),
                'min_power': float(np.min(rd_map)),
                'clutter_to_noise_ratio': float(np.median(rd_map) - np.percentile(rd_map, 10))
            }
        else:
            return {
                'mean_power': 0.0,
                'std_power': 0.0,
                'max_power': 0.0,
                'min_power': 0.0,
                'clutter_to_noise_ratio': 0.0
            }