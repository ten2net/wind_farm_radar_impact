import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any
from radarsimpy import Radar
from .cfar_detector import CFARDetector
from .doa_estimator import DOAEstimator
from .config import SignalProcessingConfig
from radarsimpy.processing import range_fft, doppler_fft, range_doppler_fft

class ISignalProcessor(ABC):
    """信号处理器接口"""
    
    @abstractmethod
    def process(self, baseband_data: np.ndarray, radar_system: Radar) -> Dict[str, Any]:
        """处理基带数据"""
        pass

class BasicSignalProcessor(ISignalProcessor):
    """基本信号处理器：距离处理"""
    
    def process(self, baseband_data: np.ndarray, radar_system: Radar) -> Dict[str, Any]:
        """执行基本距离处理"""
        range_profile = range_fft(baseband_data)
        range_profile_db = 20 * np.log10(np.abs(range_profile) + 1e-10)
        
        return {
            'range_profile': range_profile,
            'range_profile_db': range_profile_db,
            'range_bins': np.arange(range_profile.shape[2]),
            'processing_level': 'basic'
        }

class StandardSignalProcessor(ISignalProcessor):
    """标准信号处理器：距离-多普勒处理"""
    
    def __init__(self, window_type: str = 'hann'):
        self.window_type = window_type
    
    def process(self, baseband_data: np.ndarray, radar_system: Radar) -> Dict[str, Any]:
        """执行标准距离-多普勒处理"""
        num_pulses, num_samples = baseband_data.shape[1], baseband_data.shape[2]
        
        # 创建窗函数
        range_win = np.hanning(num_samples) if self.window_type == 'hann' else np.ones(num_samples)
        doppler_win = np.hanning(num_pulses) if self.window_type == 'hann' else np.ones(num_pulses)
        
        # 距离-多普勒处理
        range_doppler_map = range_doppler_fft(
            baseband_data, 
            rwin=range_win, 
            dwin=doppler_win
        )
        
        range_doppler_db = 20 * np.log10(np.abs(range_doppler_map) + 1e-10)
        
        return {
            'range_doppler_map': range_doppler_map,
            'range_doppler_db': range_doppler_db,
            'range_bins': np.arange(num_samples),
            'doppler_bins': np.arange(num_pulses),
            'processing_level': 'standard'
        }
        
class AdvancedSignalProcessor(ISignalProcessor):
    """高级信号处理器：CFAR检测 + DOA估计"""
    
    def __init__(self, config: SignalProcessingConfig):
        self.config = config
        self.cfar_detector = CFARDetector(config.cfar_type, config.cfar_params)
        self.doa_estimator = DOAEstimator(config.doa_type, config.doa_params)
    
    def process(self, baseband_data: np.ndarray, radar_system: Radar) -> Dict[str, Any]:
        """执行高级信号处理"""
        # 首先进行标准距离-多普勒处理
        std_processor = StandardSignalProcessor()
        std_result = std_processor.process(baseband_data, radar_system)
        
        # CFAR检测
        cfar_result = self._safe_cfar_detection(std_result)
        
        # DOA估计
        doa_result = self.doa_estimator.estimate(baseband_data)
        
        return {
            **std_result,
            'cfar_detections': cfar_result,
            'doa_estimates': doa_result,
            'processing_level': 'advanced'
        }
    
    def _safe_cfar_detection(self, std_result: Dict[str, Any]) -> Dict[str, Any]:
        """安全的CFAR检测，带有错误处理"""
        try:
            if 'range_doppler_db' in std_result:
                return self.cfar_detector.detect(std_result['range_doppler_db'])
            else:
                # 回退到基本检测
                return self._fallback_detection(std_result)
        except Exception as e:
            print(f"CFAR检测失败，使用回退方法: {e}")
            return self._fallback_detection(std_result)
    
    def _fallback_detection(self, std_result: Dict[str, Any]) -> Dict[str, Any]:
        """回退检测方法"""
        if 'range_doppler_db' in std_result:
            rd_map = std_result['range_doppler_db']
            threshold = np.median(rd_map) + 10
            detections = np.where(rd_map > threshold)
            
            return {
                'threshold': threshold,
                'detections': detections,
                'algorithm': 'fallback_median',
                'error': 'CFAR检测失败，使用中位数阈值'
            }
        else:
            return {
                'threshold': 0,
                'detections': (np.array([]), np.array([])),
                'algorithm': 'no_detection',
                'error': '无有效数据用于检测'
            }        