import numpy as np
from typing import Dict, Any
from radarsimpy.processing import doa_music, doa_root_music, doa_esprit, doa_bartlett, doa_capon
from scipy.signal import find_peaks
from .config import DOAType

class DOAEstimator:
    """DOA估计器"""
    
    def __init__(self, doa_type: DOAType, params: Dict[str, Any]):
        self.doa_type = doa_type
        self.params = params
        self.doa_algorithms = {
            DOAType.MUSIC: self._music_estimate,
            DOAType.ROOT_MUSIC: self._root_music_estimate,
            DOAType.ESPRIT: self._esprit_estimate,
            DOAType.BARTLETT: self._bartlett_estimate,
            DOAType.CAPON: self._capon_estimate
        }
    
    def estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """执行DOA估计"""
        if data.shape[0] <= 1:
            return {'available': False, 'message': '单通道数据，无法进行DOA估计'}
        if self.doa_type not in self.doa_algorithms:
            raise ValueError(f"不支持的DOA算法: {self.doa_type}")
        return self.doa_algorithms[self.doa_type](data)
    
    def _compute_covariance_matrix(self, data: np.ndarray) -> np.ndarray:
        """计算协方差矩阵"""
        data_2d = data.mean(axis=2)
        return np.cov(data_2d)
    
    def _music_estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """MUSIC算法DOA估计"""
        cov_mat = self._compute_covariance_matrix(data)
        nsig = min(data.shape[0] - 1, 3)
        try:
            doa_angles, doa_idx, ps_db = doa_music(cov_mat, nsig=nsig, **self.params)
            return {'available': True, 'doa_angles': doa_angles.tolist(), 'spectrum': ps_db, 'algorithm': 'music'}
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def _root_music_estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """Root-MUSIC算法DOA估计"""
        cov_mat = self._compute_covariance_matrix(data)
        nsig = min(data.shape[0] - 1, 3)
        try:
            doa_angles = doa_root_music(cov_mat, nsig=nsig, **self.params)
            return {'available': True, 'doa_angles': doa_angles.tolist(), 'algorithm': 'root_music'}
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def _esprit_estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """ESPRIT算法DOA估计"""
        cov_mat = self._compute_covariance_matrix(data)
        nsig = min(data.shape[0] - 1, 3)
        try:
            doa_angles = doa_esprit(cov_mat, nsig=nsig, **self.params)
            return {'available': True, 'doa_angles': doa_angles.tolist(), 'algorithm': 'esprit'}
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def _bartlett_estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """Bartlett波束形成DOA估计"""
        cov_mat = self._compute_covariance_matrix(data)
        try:
            spectrum = doa_bartlett(cov_mat, **self.params)
            peaks = find_peaks(spectrum)[0]
            doa_angles = self.params['scanangles'][peaks[:3]]
            return {'available': True, 'doa_angles': doa_angles.tolist(), 'spectrum': spectrum, 'algorithm': 'bartlett'}
        except Exception as e:
            return {'available': False, 'error': str(e)}
    
    def _capon_estimate(self, data: np.ndarray) -> Dict[str, Any]:
        """Capon波束形成DOA估计"""
        cov_mat = self._compute_covariance_matrix(data)
        try:
            spectrum = doa_capon(cov_mat, **self.params)
            peaks = find_peaks(spectrum)[0]
            doa_angles = self.params['scanangles'][peaks[:3]]
            return {'available': True, 'doa_angles': doa_angles.tolist(), 'spectrum': spectrum, 'algorithm': 'capon'}
        except Exception as e:
            return {'available': False, 'error': str(e)}