# src/wind_farm_radar_impact/processing/__init__.py
from .stft_processor import STFTProcessor
from .range_doppler_processor import RangeDopplerProcessor
from .cfar_processor import CFARProcessor

class ProcessorFactory:
    """信号处理器工厂"""
    
    @staticmethod
    def create_processor(processor_type: str, config_manager):
        """创建指定类型的处理器"""
        processors = {
            'stft': STFTProcessor,
            'range_doppler': RangeDopplerProcessor,
            'cfar': CFARProcessor
        }
        
        if processor_type not in processors:
            raise ValueError(f"不支持的处理器类型: {processor_type}")
        
        return processors[processor_type](config_manager)