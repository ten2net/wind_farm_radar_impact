import numpy as np
from typing import Dict, Any, Tuple, List
import logging

logger = logging.getLogger(__name__)

class DetectionAnalyzer:
    """检测分析器"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
    
    def perform_detection(self, signal_result: Dict[str, Any], 
                         targets_state: Dict[str, Any]) -> Dict[str, Any]:
        """执行目标检测"""
        processing_level = signal_result.get('processing_level', 'basic')
        
        try:
            if processing_level == 'advanced' and 'cfar_detections' in signal_result:
                # 使用CFAR检测结果
                cfar_result = signal_result['cfar_detections']
                detections = cfar_result.get('detections', (np.array([]), np.array([])))
                threshold = self._extract_threshold(cfar_result.get('threshold'))
            else:
                # 回退到基本检测
                detections, threshold = self._fallback_detection(signal_result)
            
            # 关联检测与真实目标
            target_detections = self._associate_detections(detections, targets_state)
            
            return {
                'raw_detections': detections,
                'associated_detections': target_detections,
                'detection_threshold': float(threshold),  # 确保是标量
                'processing_level': processing_level,
                'detection_count': len(target_detections)
            }
            
        except Exception as e:
            self.logger.error(f"目标检测失败: {e}")
            return self._create_fallback_result()
    
    def _extract_threshold(self, threshold) -> float:
        """从阈值数据中提取标量阈值"""
        if threshold is None:
            return 0.0
        
        # 如果阈值是数组，计算平均值
        if isinstance(threshold, (np.ndarray, list)):
            if hasattr(threshold, 'size') and threshold.size > 0:
                return float(np.mean(threshold))
            else:
                return 0.0
        # 如果阈值是标量，直接转换
        elif isinstance(threshold, (int, float, np.number)):
            return float(threshold)
        else:
            self.logger.warning(f"无法处理的阈值类型: {type(threshold)}")
            return 0.0
    
    def _fallback_detection(self, signal_result: Dict[str, Any]) -> Tuple[Tuple, float]:
        """回退检测方法"""
        try:
            if 'range_doppler_db' in signal_result:
                rd_map = signal_result['range_doppler_db']
                # 确保rd_map是2D数组
                if rd_map.ndim == 3:
                    rd_map = rd_map[0]  # 取第一个通道
                
                threshold_value = np.median(rd_map) + 10
                detections = np.where(rd_map > threshold_value)
                return detections, float(threshold_value)
            else:
                return (np.array([]), np.array([])), 0.0
        except Exception as e:
            self.logger.error(f"回退检测失败: {e}")
            return (np.array([]), np.array([])), 0.0
    
    def _associate_detections(self, detections: Tuple, targets_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """关联检测与真实目标"""
        associated_detections = []
        
        if not detections or len(detections[0]) == 0:
            return associated_detections
        
        try:
            # 简化的数据关联实现
            # 这里可以实现更复杂的数据关联算法，例如最近邻关联、概率数据关联等
            
            # 提取检测点的坐标
            detection_points = list(zip(detections[0], detections[1]))
            
            # 对每个检测点，寻找最近的目标
            for i, (doppler_idx, range_idx) in enumerate(detection_points):
                detection_info = {
                    'id': i,
                    'doppler_bin': int(doppler_idx),
                    'range_bin': int(range_idx),
                    'associated_targets': []
                }
                
                # 这里可以添加更复杂的数据关联逻辑
                # 目前只是简单返回检测点信息
                associated_detections.append(detection_info)
                
        except Exception as e:
            self.logger.error(f"数据关联失败: {e}")
        
        return associated_detections
    
    def _create_fallback_result(self) -> Dict[str, Any]:
        """创建回退结果"""
        return {
            'raw_detections': (np.array([]), np.array([])),
            'associated_detections': [],
            'detection_threshold': 0.0,
            'processing_level': 'error',
            'detection_count': 0,
            'error': '检测失败'
        }
    
    def calculate_detection_metrics(self, detection_results: List[Dict[str, Any]], 
                                  ground_truth: Dict[str, Any]) -> Dict[str, Any]:
        """计算检测性能指标"""
        try:
            total_detections = sum(len(result.get('associated_detections', [])) 
                                 for result in detection_results)
            
            # 计算检测概率和虚警率（简化实现）
            # 这里需要真实的ground truth数据来进行准确计算
            
            return {
                'total_detections': total_detections,
                'average_detections_per_frame': total_detections / max(len(detection_results), 1),
                'detection_probability': 0.0,  # 需要ground truth计算
                'false_alarm_rate': 0.0,       # 需要ground truth计算
            }
        except Exception as e:
            self.logger.error(f"计算检测指标失败: {e}")
            return {
                'total_detections': 0,
                'average_detections_per_frame': 0.0,
                'detection_probability': 0.0,
                'false_alarm_rate': 0.0,
                'error': str(e)
            }