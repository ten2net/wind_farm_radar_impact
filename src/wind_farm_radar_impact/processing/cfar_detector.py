import numpy as np
from typing import Dict, Any
from radarsimpy.processing import cfar_ca_1d, cfar_ca_2d, cfar_os_1d, cfar_os_2d
from .config import CFARType

class CFARDetector:
    """CFAR检测器"""
    
    def __init__(self, cfar_type: CFARType, params: Dict[str, Any]):
        self.cfar_type = cfar_type
        self.params = params
        self.cfar_algorithms = {
            CFARType.CA_1D: self._ca_1d_detect,
            CFARType.CA_2D: self._ca_2d_detect,
            CFARType.OS_1D: self._os_1d_detect,
            CFARType.OS_2D: self._os_2d_detect
        }
    
    def detect(self, data: np.ndarray) -> Dict[str, Any]:
        """执行CFAR检测"""
        if self.cfar_type not in self.cfar_algorithms:
            raise ValueError(f"不支持的CFAR类型: {self.cfar_type}")
        
        # 确保数据是实数类型
        if np.iscomplexobj(data):
            data = np.abs(data)
        
        return self.cfar_algorithms[self.cfar_type](data)
    
    def _ca_1d_detect(self, data: np.ndarray) -> Dict[str, Any]:
        """一维CA-CFAR检测"""
        # 确保pfa是标量浮点数
        pfa = float(self.params.get('pfa', 1e-6))
        
        # 对多普勒维求平均，得到距离维数据
        range_data = np.mean(data, axis=0) if data.ndim > 1 else data
        
        cfar_threshold = cfar_ca_1d(
            range_data,
            guard=int(self.params['guard'][0]),
            trailing=int(self.params['trailing'][0]),
            pfa=pfa
        )
        
        detections = np.where(range_data > cfar_threshold)
        
        return {
            'threshold': cfar_threshold,
            'detections': detections,
            'algorithm': 'ca_1d',
            'pfa': pfa
        }
    
    def _ca_2d_detect(self, data: np.ndarray) -> Dict[str, Any]:
        """二维CA-CFAR检测"""
        # 确保pfa是标量浮点数
        pfa = float(self.params.get('pfa', 1e-6))
        
        # 确保guard和trailing是整数列表
        guard = [int(g) for g in self.params['guard']]
        trailing = [int(t) for t in self.params['trailing']]
        
        # 使用第一个通道的数据
        if data.ndim == 3:  # [channels, doppler, range]
            detection_data = data[0, :, :]
        else:  # [doppler, range]
            detection_data = data
        
        try:
            cfar_threshold = cfar_ca_2d(
                detection_data,
                guard=guard,
                trailing=trailing,
                pfa=pfa
            )
            
            detections = np.where(detection_data > cfar_threshold)
            
            return {
                'threshold': cfar_threshold,
                'detections': detections,
                'algorithm': 'ca_2d',
                'pfa': pfa
            }
        except Exception as e:
            print(f"CFAR检测错误: {e}")
            # 返回默认阈值
            threshold_value = np.median(detection_data) + 10
            cfar_threshold = np.full_like(detection_data, threshold_value)
            detections = np.where(detection_data > cfar_threshold)
            
            return {
                'threshold': cfar_threshold,
                'detections': detections,
                'algorithm': 'ca_2d_fallback',
                'pfa': pfa,
                'error': str(e)
            }
    
    def _os_1d_detect(self, data: np.ndarray) -> Dict[str, Any]:
        """一维OS-CFAR检测"""
        pfa = float(self.params.get('pfa', 1e-6))
        k = int(self.params.get('k', int(self.params['trailing'][0] * 0.75)))
        
        # 对多普勒维求平均
        range_data = np.mean(data, axis=0) if data.ndim > 1 else data
        
        cfar_threshold = cfar_os_1d(
            range_data,
            guard=int(self.params['guard'][0]),
            trailing=int(self.params['trailing'][0]),
            k=k,
            pfa=pfa
        )
        
        detections = np.where(range_data > cfar_threshold)
        
        return {
            'threshold': cfar_threshold,
            'detections': detections,
            'algorithm': 'os_1d',
            'pfa': pfa,
            'k_value': k
        }
    
    def _os_2d_detect(self, data: np.ndarray) -> Dict[str, Any]:
        """二维OS-CFAR检测"""
        pfa = float(self.params.get('pfa', 1e-6))
        guard = [int(g) for g in self.params['guard']]
        trailing = [int(t) for t in self.params['trailing']]
        k = int(self.params.get('k', int((trailing[0] + trailing[1]) * 0.75)))
        
        # 使用第一个通道的数据
        if data.ndim == 3:
            detection_data = data[0, :, :]
        else:
            detection_data = data
        
        try:
            cfar_threshold = cfar_os_2d(
                detection_data,
                guard=guard,
                trailing=trailing,
                k=k,
                pfa=pfa
            )
            
            detections = np.where(detection_data > cfar_threshold)
            
            return {
                'threshold': cfar_threshold,
                'detections': detections,
                'algorithm': 'os_2d',
                'pfa': pfa,
                'k_value': k
            }
        except Exception as e:
            print(f"OS-CFAR检测错误: {e}")
            # 返回默认阈值
            threshold_value = np.median(detection_data) + 10
            cfar_threshold = np.full_like(detection_data, threshold_value)
            detections = np.where(detection_data > cfar_threshold)
            
            return {
                'threshold': cfar_threshold,
                'detections': detections,
                'algorithm': 'os_2d_fallback',
                'pfa': pfa,
                'k_value': k,
                'error': str(e)
            }