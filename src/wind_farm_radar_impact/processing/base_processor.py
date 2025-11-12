import numpy as np
from abc import ABC, abstractmethod
from typing import Dict, Any
from radarsimpy import Radar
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