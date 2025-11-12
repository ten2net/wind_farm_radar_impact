import radarsimpy
from radarsimpy import Radar, Transmitter, Receiver
from typing import Dict, Any

class RadarFactory:
    """雷达系统工厂类"""
    
    @staticmethod
    def create_radar_system(config: Dict[str, Any]) -> Radar:
        """创建雷达系统"""
        tx_config = config['radar']['transmitter']
        rx_config = config['radar']['receiver']
        
        # 创建发射器
        transmitter = Transmitter(
            f=tx_config['frequency'],
            t=tx_config['pulse_width'],
            tx_power=10 * np.log10(tx_config['tx_power'] / 1e-3),  # 转换为dBm
            pulses=tx_config['pulses'],
            prp=tx_config['prp'],
            channels=[dict(location=tx_config['tx_location'])]
        )
        
        # 创建接收器
        receiver = Receiver(
            fs=rx_config['sampling_rate'],
            noise_figure=rx_config['noise_figure'],
            rf_gain=rx_config['rf_gain'],
            baseband_gain=rx_config['baseband_gain'],
            load_resistor=rx_config['load_resistor'],
            channels=[dict(location=rx_config['rx_location'])]
        )
        
        return Radar(transmitter=transmitter, receiver=receiver)
