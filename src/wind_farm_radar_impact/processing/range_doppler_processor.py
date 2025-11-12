# src/wind_farm_radar_impact/processing/range_doppler_processor.py
from .base_processor import BaseProcessor
import numpy as np
from scipy import signal
from typing import Dict, Any, Tuple

class RangeDopplerProcessor(BaseProcessor):
    """距离多普勒处理器"""
    
    def process(self, baseband_data: np.ndarray, radar) -> Dict[str, Any]:
        """计算距离多普勒图"""
        self.validate_input(baseband_data, 3)
        
        config = self.config_manager.get('processing.range_doppler')
        
        # 获取第一个通道的数据
        data = baseband_data[0]  # 形状: (脉冲数, 采样点数)
        
        # 计算距离多普勒图
        range_axis, doppler_axis, rd_map = self._compute_range_doppler(
            data, radar, config
        )
        
        return {
            'range_axis': range_axis,
            'doppler_axis': doppler_axis,
            'rd_map': rd_map,
            'rd_map_db': 20 * np.log10(np.abs(rd_map))
        }
    
    def _compute_range_doppler(self, data: np.ndarray, radar, config: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """计算距离多普勒图的核心算法"""
        num_pulses, samples_per_pulse = data.shape
        
        # 选择窗函数
        window_func = getattr(signal.windows, config['window'])
        range_window = window_func(samples_per_pulse)
        doppler_window = window_func(num_pulses)
        
        # 距离FFT
        range_fft_size = config['range_fft_size']
        range_profile = np.fft.fft(
            data * range_window[np.newaxis, :], 
            n=range_fft_size, 
            axis=1
        )
        
        # 计算距离轴
        c = 3e8
        fs = radar.radar_prop["receiver"].bb_prop["fs"]
        freq = np.fft.fftfreq(range_fft_size, 1/fs)
        range_axis = c * freq / (2 * radar.radar_prop["transmitter"].rf_prop["freq"])
        
        # 只取正频率部分
        positive_range_idx = range_axis >= 0
        range_axis = range_axis[positive_range_idx]
        range_profile = range_profile[:, positive_range_idx]
        
        # 多普勒FFT
        doppler_fft_size = config['doppler_fft_size']
        range_doppler_map = np.fft.fft(
            range_profile * doppler_window[:, np.newaxis], 
            n=doppler_fft_size, 
            axis=0
        )
        
        # 计算多普勒轴
        pri = self.config_manager.get('radar.transmitter.pri')
        doppler_freq = np.fft.fftshift(np.fft.fftfreq(doppler_fft_size, pri))
        doppler_axis = doppler_freq * radar.wavelength / 2
        
        # 频率重排
        range_doppler_map = np.fft.fftshift(range_doppler_map, axes=0)
        
        return range_axis, doppler_axis, range_doppler_map