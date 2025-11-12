import matplotlib.pyplot as plt
import numpy as np
from typing import Optional, Union, Dict, Any

class SignalVisualizer:
    """信号可视化器"""
    
    def __init__(self):
        self.fig = None
        self.ax = None
    
    def plot_range_doppler(self, range_doppler_db: np.ndarray, time_step: int = 0) -> plt.Figure:
        """绘制距离-多普勒图"""
        try:
            if range_doppler_db is None:
                print("警告: 无距离-多普勒数据可绘制")
                return None
                
            self.fig, self.ax = plt.subplots(figsize=(10, 8))
            
            # 处理不同维度的数据
            if range_doppler_db.ndim == 3:
                data = range_doppler_db[0]  # 取第一个通道
            else:
                data = range_doppler_db
            
            # 确保数据是2D的
            if data.ndim != 2:
                print(f"警告: 期望2D数据，但得到{data.ndim}D数据")
                if data.ndim == 1:
                    data = data.reshape(1, -1)
                elif data.ndim > 2:
                    data = data.reshape(data.shape[0], -1)
            
            im = self.ax.imshow(data, aspect='auto', cmap='jet', 
                              extent=[0, data.shape[1], 0, data.shape[0]])
            self.ax.set_xlabel('Range Bin')
            self.ax.set_ylabel('Doppler Bin')
            self.ax.set_title(f'Range-Doppler Map (Time Step: {time_step})')
            
            plt.colorbar(im, ax=self.ax, label='Power (dB)')
            
            return self.fig
            
        except Exception as e:
            print(f"绘制距离-多普勒图失败: {e}")
            return None
    
    def plot_cfar_detections(self, range_doppler_db: np.ndarray, 
                           cfar_detections: Dict[str, Any]) -> plt.Figure:
        """绘制CFAR检测结果"""
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # 处理输入数据
            if range_doppler_db.ndim == 3:
                data = range_doppler_db[0]
            else:
                data = range_doppler_db
            
            # 原始距离-多普勒图
            im1 = ax1.imshow(data, aspect='auto', cmap='jet')
            ax1.set_title('Original Range-Doppler Map')
            ax1.set_xlabel('Range Bin')
            ax1.set_ylabel('Doppler Bin')
            plt.colorbar(im1, ax=ax1)
            
            # CFAR检测结果
            im2 = ax2.imshow(data, aspect='auto', cmap='jet')
            detections = cfar_detections.get('detections', (np.array([]), np.array([])))
            if len(detections) == 2 and len(detections[0]) > 0:
                ax2.scatter(detections[1], detections[0], c='red', s=10, marker='x', label='Detections')
            
            ax2.set_title('CFAR Detections')
            ax2.set_xlabel('Range Bin')
            ax2.set_ylabel('Doppler Bin')
            # ax2.legend()
            plt.colorbar(im2, ax=ax2)
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制CFAR检测结果失败: {e}")
            return None
    
    def plot_doa_spectrum(self, doa_spectrum: np.ndarray, 
                         scan_angles: np.ndarray,
                         title: Optional[str] = None) -> plt.Figure:
        """绘制DOA谱"""
        try:
            self.fig, self.ax = plt.subplots(figsize=(10, 6))
            
            self.ax.plot(scan_angles, doa_spectrum, 'b-', linewidth=2)
            self.ax.set_xlabel('Angle (degrees)')
            self.ax.set_ylabel('Spectrum (dB)')
            
            if title is None:
                title = 'DOA Spectrum'
            self.ax.set_title(title)
            self.ax.grid(True)
            
            # 标记峰值
            peaks = self._find_peaks(doa_spectrum)
            if len(peaks) > 0:
                peak_angles = scan_angles[peaks]
                peak_values = doa_spectrum[peaks]
                self.ax.scatter(peak_angles, peak_values, c='red', s=50, zorder=5)
                
                for i, (angle, value) in enumerate(zip(peak_angles, peak_values)):
                    self.ax.annotate(f'{angle:.1f}°', 
                                   xy=(angle, value), 
                                   xytext=(5, 5), 
                                   textcoords='offset points')
            
            return self.fig
            
        except Exception as e:
            print(f"绘制DOA谱失败: {e}")
            return None
    
    def plot_range_profile(self, range_profile: np.ndarray, 
                          title: Optional[str] = None) -> plt.Figure:
        """绘制距离剖面图"""
        try:
            self.fig, self.ax = plt.subplots(figsize=(10, 6))
            
            # 处理不同维度的数据
            if range_profile.ndim > 1:
                # 对多普勒维求平均
                profile = np.mean(range_profile, axis=0)
            else:
                profile = range_profile
            
            range_bins = np.arange(len(profile))
            self.ax.plot(range_bins, profile, 'b-', linewidth=2)
            self.ax.set_xlabel('Range Bin')
            self.ax.set_ylabel('Power (dB)')
            
            if title is None:
                title = 'Range Profile'
            self.ax.set_title(title)
            self.ax.grid(True)
            
            return self.fig
            
        except Exception as e:
            print(f"绘制距离剖面图失败: {e}")
            return None
    
    def plot_doppler_spectrum(self, doppler_spectrum: np.ndarray, 
                             doppler_bins: np.ndarray,
                             title: Optional[str] = None) -> plt.Figure:
        """绘制多普勒谱"""
        try:
            self.fig, self.ax = plt.subplots(figsize=(10, 6))
            
            self.ax.plot(doppler_bins, doppler_spectrum, 'b-', linewidth=2)
            self.ax.set_xlabel('Doppler Bin')
            self.ax.set_ylabel('Power (dB)')
            
            if title is None:
                title = 'Doppler Spectrum'
            self.ax.set_title(title)
            self.ax.grid(True)
            
            return self.fig
            
        except Exception as e:
            print(f"绘制多普勒谱失败: {e}")
            return None
    
    def _find_peaks(self, data: np.ndarray, height: Optional[float] = None, 
                   distance: int = 5) -> np.ndarray:
        """简单的峰值查找"""
        try:
            from scipy.signal import find_peaks
            
            peaks, _ = find_peaks(data, height=height, distance=distance)
            return peaks
        except ImportError:
            # 如果scipy不可用，使用简单方法
            peaks = []
            for i in range(1, len(data)-1):
                if data[i] > data[i-1] and data[i] > data[i+1]:
                    if height is None or data[i] > height:
                        peaks.append(i)
            return np.array(peaks)