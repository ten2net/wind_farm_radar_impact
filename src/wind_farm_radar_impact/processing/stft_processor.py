# src/wind_farm_radar_impact/processing/stft_processor.py
from .base_processor import BaseProcessor
from scipy.signal import stft
import numpy as np
from typing import Dict, Any, Tuple

class STFTProcessor(BaseProcessor):
    """STFT信号处理器"""
    
    def process(self, signal: np.ndarray, fs: float) -> Dict[str, Any]:
        """执行STFT分析"""
        self.validate_input(signal, 1)
        
        config = self.config_manager.get('processing.stft')
        
        # 执行STFT
        f, t, Zxx = stft(
            signal,
            fs=fs,
            nperseg=config['nperseg'],
            noverlap=config['noverlap'],
            nfft=config['nfft'],
            return_onesided=False,
        )
        
        # 频率重排
        f_ordered, Zxx_shifted = self._shift_frequencies(f, Zxx)
        
        return {
            'frequencies': f_ordered,
            'time': t,
            'spectrogram': Zxx_shifted,
            'magnitude_db': 20 * np.log10(np.abs(Zxx_shifted))
        }
    
    def _shift_frequencies(self, f: np.ndarray, Zxx: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """频率重排（零频在中心）"""
        idx_neg = np.where(f < 0)
        idx_pos = np.where(f >= 0)
        
        f_ordered = np.concatenate([f[idx_neg[0]], f[idx_pos[0]]])
        Zxx_shifted = Zxx[np.concatenate([idx_neg[0], idx_pos[0]]), :]
        
        return f_ordered, Zxx_shifted