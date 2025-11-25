import numpy as np
from radarsimpy import Radar, Transmitter, Receiver
from typing import Dict, Any

class RadarSystemBuilder:
    """雷达系统构建器"""
    
    def __init__(self, radar_config: Dict[str, Any]):
        self.radar_config = radar_config
    
    def build_radar_system(self) -> Radar:
        """构建雷达系统"""
        radar_params = self.radar_config['parameters']
        
        # 示例：30 dB增益的方向图
        antenna_gain = 30  # dBi
        az_angle = np.arange(-20, 21, 1)
        az_pattern = 20 * np.log10(np.cos(az_angle / 180 * np.pi) ** 500) + antenna_gain
        el_angle = np.arange(-20, 21, 1)
        el_pattern = 20 * np.log10((np.cos(el_angle / 180 * np.pi)) ** 400) + antenna_gain  
        tx_channel = dict(
            location=[0,0,50],
            azimuth_angle=az_angle,
            azimuth_pattern=az_pattern,
            elevation_angle=el_angle,
            elevation_pattern=el_pattern,
            speed=[0, 0, 0]
        )                 
        # 创建发射器
        transmitter = Transmitter(
            f=[9.2e9,9.7e9],
            t=100e-6,
            tx_power=100, 
            pulses=64,
            prp=100e-6, # 1.0 / radar_params['prf'],
            channels=[tx_channel]
            # channels=[dict(location=(0, 0, 0))]
        )
        
        rx_channel = dict(
            location=[0, 0, 50],
            azimuth_angle=az_angle,
            azimuth_pattern=az_pattern,
            elevation_angle=el_angle,
            elevation_pattern=el_pattern,
            speed=[0, 0, 0]
        )         
        
        # 创建接收器
        receiver = Receiver(
            fs=100e6,
            noise_figure=6,
            rf_gain=30.0,
            baseband_gain=40.0,
            # load_resistor=1000,
            channels=[rx_channel]
            # channels=[dict(location=(0, 0, 0))]
        )
        
        return Radar(transmitter=transmitter, 
                     receiver=receiver,
                     location=[0, 0, 50],
                     speed=[0, 0, 0],
                     seed=42
                     )
    
    def validate_config(self) -> bool:
        """验证雷达配置"""
        required_params = ['frequency', 'pulse_width', 'peak_power', 'prf']
        radar_params = self.radar_config.get('parameters', {})
        
        for param in required_params:
            if param not in radar_params:
                raise ValueError(f"缺少必需的雷达参数: {param}")
        
        return True