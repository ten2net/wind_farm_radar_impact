from .base_processor import ISignalProcessor, BasicSignalProcessor, StandardSignalProcessor, AdvancedSignalProcessor
from .config import SignalProcessingConfig, SignalProcessingLevel
from radarsimpy import Radar
import numpy as np
from typing import Dict, Any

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