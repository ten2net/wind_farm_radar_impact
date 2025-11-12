import numpy as np
import radarsimpy
from radarsimpy import Radar, Transmitter, Receiver
from typing import Dict, Any

class RadarSystemBuilder:
    """雷达系统构建器"""
    
    def __init__(self, radar_config: Dict[str, Any]):
        self.radar_config = radar_config
    
    def build_radar_system(self) -> Radar:
        """构建雷达系统"""
        radar_params = self.radar_config['parameters']
        
        # 创建发射器
        transmitter = Transmitter(
            f=9.4e9,
            t=50e-6,
            tx_power=10 * np.log10(radar_params['peak_power'] / 1e-3),
            pulses=128,
            prp=1.0 / radar_params['prf'],
            channels=[dict(location=(0, 0, 0))]
        )
        
        # 创建接收器
        receiver = Receiver(
            fs=2.0 / 50e-6,
            noise_figure=4.0,
            rf_gain=20.0,
            baseband_gain=50.0,
            load_resistor=1000,
            channels=[dict(location=(0, 0, 0))]
        )
        
        return Radar(transmitter=transmitter, receiver=receiver)
    
    def validate_config(self) -> bool:
        """验证雷达配置"""
        required_params = ['frequency', 'pulse_width', 'peak_power', 'prf']
        radar_params = self.radar_config.get('parameters', {})
        
        for param in required_params:
            if param not in radar_params:
                raise ValueError(f"缺少必需的雷达参数: {param}")
        
        return True