import numpy as np
from typing import Dict, List, Any

class PerformanceAnalyzer:
    """性能分析器"""
    
    def analyze_simulation(self, simulation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """分析仿真性能"""
        if not simulation_results:
            return {}
        
        processing_times = [r.get('simulation_time', 0) for r in simulation_results]
        detection_counts = [len(r.get('detections', {}).get('associated_detections', [])) 
                           for r in simulation_results]
        
        return {
            'total_timesteps': len(simulation_results),
            'average_processing_time': float(np.mean(processing_times)),
            'max_processing_time': float(np.max(processing_times)),
            'min_processing_time': float(np.min(processing_times)),
            'total_detections': int(np.sum(detection_counts)),
            'average_detections_per_timestep': float(np.mean(detection_counts))
        }
    
    def generate_report(self, simulation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """生成性能报告"""
        performance_metrics = self.analyze_simulation(simulation_results)
        
        # 添加处理级别信息
        if simulation_results:
            first_result = simulation_results[0]
            processing_level = first_result.get('signal_processing', {}).get('processing_level', 'unknown')
            performance_metrics['processing_level'] = processing_level
        
        return performance_metrics