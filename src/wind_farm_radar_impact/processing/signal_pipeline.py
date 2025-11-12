from .base_processor import ISignalProcessor, BasicSignalProcessor, StandardSignalProcessor
from .cfar_detector import CFARDetector
from .doa_estimator import DOAEstimator
from .config import SignalProcessingConfig, SignalProcessingLevel
from radarsimpy import Radar
import numpy as np
from typing import Dict, Any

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

class SignalProcessingPipeline:
    """信号处理管道"""
    
    def __init__(self, config: SignalProcessingConfig):
        self.config = config
        self.processor = self._create_processor()
    
    def _create_processor(self) -> ISignalProcessor:
        """根据配置创建信号处理器"""
        if self.config.level == SignalProcessingLevel.BASIC:
            return BasicSignalProcessor()
        elif self.config.level == SignalProcessingLevel.STANDARD:
            return StandardSignalProcessor()
        elif self.config.level == SignalProcessingLevel.ADVANCED:
            return AdvancedSignalProcessor(self.config)
        else:
            raise ValueError(f"不支持的信号处理级别: {self.config.level}")
    
    def process(self, baseband_data: np.ndarray, radar_system: Radar) -> Dict[str, Any]:
        """处理基带数据"""
        try:
            return self.processor.process(baseband_data, radar_system)
        except Exception as e:
            print(f"信号处理失败: {e}")
            # 返回基本处理结果
            basic_processor = BasicSignalProcessor()
            result = basic_processor.process(baseband_data, radar_system)
            result['processing_error'] = str(e)
            return result