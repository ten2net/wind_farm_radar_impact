# src/wind_farm_radar_impact/visualization/visualizer_factory.py
from .model_visualizer import ModelVisualizer
from .signal_visualizer import SignalVisualizer
from .spectrogram_visualizer import SpectrogramVisualizer
from .range_doppler_visualizer import RangeDopplerVisualizer
from .animation_visualizer import AnimationVisualizer

class VisualizerFactory:
    """可视化器工厂"""
    
    @staticmethod
    def create_visualizer(visualizer_type: str, config_manager):
        """创建指定类型的可视化器"""
        visualizers = {
            'model': ModelVisualizer,
            'iq_signals': SignalVisualizer,
            'spectrogram': SpectrogramVisualizer,
            'range_doppler': RangeDopplerVisualizer,
            'animation': AnimationVisualizer
        }
        
        if visualizer_type not in visualizers:
            raise ValueError(f"不支持的可视化器类型: {visualizer_type}")
        
        return visualizers[visualizer_type](config_manager)