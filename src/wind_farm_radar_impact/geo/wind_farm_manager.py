import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from .coordinate_transformer import CoordinateTransformer

class WindFarmManager:
    """风电场管理器"""
    
    def __init__(self, config: Dict[str, Any], radar_location: Tuple[float, float]):
        self.config = config
        self.radar_location = radar_location
        self.coord_transformer = CoordinateTransformer(radar_location)
        self.turbines = self._initialize_turbines()
    
    def _initialize_turbines(self) -> List[Dict[str, Any]]:
        """初始化风机配置"""
        turbines = []
        wind_farm_config = self.config['wind_farm']
        
        for turbine_config in wind_farm_config['turbines']:
            # 转换坐标到局部ENU系
            lon, lat = turbine_config['location']
            x, y, z = self.coord_transformer.wgs84_to_enu(lon, lat, turbine_config['hub_height'])
            
            turbine = {
                'id': turbine_config['id'],
                'location_enu': (x, y, z),
                'location_wgs84': (lon, lat, turbine_config['hub_height']),
                'hub_height': turbine_config['hub_height'],
                'rotor_diameter': turbine_config['rotor_diameter'],
                'blade_length': turbine_config['blade_length'],
                'rotation_speed_rpm': turbine_config['rotation_speed'],
                'rotation_speed_rads': turbine_config['rotation_speed'] * 2 * np.pi / 60,
                'model_path': turbine_config['model'],
                'rcs_model': self._create_turbine_rcs_model(turbine_config)
            }
            turbines.append(turbine)
        
        return turbines
    
    def _create_turbine_rcs_model(self, turbine_config: Dict[str, Any]) -> Dict[str, Any]:
        """创建风机RCS模型"""
        # 简化模型：考虑塔筒、机舱、旋转叶片的不同RCS特性
        return {
            'tower': {'rcs_mean': 20.0, 'rcs_std': 5.0},  # 塔筒RCS (dBsm)
            'nacelle': {'rcs_mean': 15.0, 'rcs_std': 3.0}, # 机舱RCS
            'blades': {
                'rcs_mean': 10.0,    # 叶片平均RCS
                'rcs_std': 8.0,      # 叶片RCS起伏
                'doppler_modulation': True,  # 多普勒调制
                'flash_characteristics': {    # 叶片闪烁特性
                    'period': 1.0 / (turbine_config['rotation_speed'] / 60),  # 旋转周期
                    'duration': 0.01  # 闪烁持续时间
                }
            }
        }
    
    def get_turbine_locations_enu(self) -> np.ndarray:
        """获取所有风机的ENU坐标"""
        return np.array([t['location_enu'] for t in self.turbines])
    
    def calculate_radar_parameters(self) -> Dict[str, Any]:
        """计算雷达相关参数"""
        turbine_locations = self.get_turbine_locations_enu()
        radar_enu = np.array([0, 0, 0])  # 雷达在原点
        
        # 计算距离和角度
        ranges = np.linalg.norm(turbine_locations - radar_enu, axis=1)
        angles_az = np.arctan2(turbine_locations[:, 1], turbine_locations[:, 0])
        angles_el = np.arcsin(turbine_locations[:, 2] / ranges)
        
        return {
            'min_range': float(np.min(ranges)),
            'max_range': float(np.max(ranges)),
            'mean_range': float(np.mean(ranges)),
            'azimuth_span': float(np.ptp(angles_az)),
            'elevation_span': float(np.ptp(angles_el)),
            'range_resolution_required': float(np.min(ranges) * 0.01)  # 距离分辨率要求
        }
