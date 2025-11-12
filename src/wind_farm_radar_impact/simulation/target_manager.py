import numpy as np
from typing import List, Dict, Any, Tuple
from ..geo.coordinate_transformer import CoordinateTransformer

class TargetManager:
    """目标管理器"""
    
    def __init__(self, config: Dict[str, Any], radar_location: Tuple[float, float]):
        self.config = config
        self.radar_location = radar_location
        self.coord_transformer = CoordinateTransformer(radar_location)
        self.targets = self._initialize_targets()
    
    def _initialize_targets(self) -> Dict[str, List[Dict[str, Any]]]:
        """初始化目标配置"""
        targets = {'airborne': [], 'surface': []}
        
        # 初始化空中目标
        for target_config in self.config['targets']['airborne']:
            airborne_target = self._create_airborne_target(target_config)
            targets['airborne'].append(airborne_target)
        
        # 初始化水面目标
        for target_config in self.config['targets']['surface']:
            surface_target = self._create_surface_target(target_config)
            targets['surface'].append(surface_target)
        
        return targets
    
    def _create_airborne_target(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """创建空中目标"""
        # 转换起始位置到ENU系
        start_lon, start_lat, start_alt = config['flight_paths'][0]['start']
        start_x, start_y, start_z = self.coord_transformer.wgs84_to_enu(start_lon, start_lat, start_alt)
        
        end_lon, end_lat, end_alt = config['flight_paths'][0]['end']
        end_x, end_y, end_z = self.coord_transformer.wgs84_to_enu(end_lon, end_lat, end_alt)
        
        return {
            'id': config['id'],
            'type': config['type'],
            'rcs': config['rcs'],
            'speed_range': config['speed_range'],
            'altitude_range': config['altitude_range'],
            'start_position': (start_x, start_y, start_z),
            'end_position': (end_x, end_y, end_z),
            'current_position': (start_x, start_y, start_z),
            'velocity': self._calculate_initial_velocity(config),
            'trajectory': self._generate_trajectory(config)
        }
    
    def _create_surface_target(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """创建水面目标"""
        # 转换起始位置到ENU系
        start_lon, start_lat = config['routes'][0]['start']
        start_x, start_y, _ = self.coord_transformer.wgs84_to_enu(start_lon, start_lat, 0)
        
        end_lon, end_lat = config['routes'][0]['end']
        end_x, end_y, _ = self.coord_transformer.wgs84_to_enu(end_lon, end_lat, 0)
        
        return {
            'id': config['id'],
            'type': config['type'],
            'rcs': config['rcs'],
            'speed_range': config['speed_range'],
            'start_position': (start_x, start_y, 0),
            'end_position': (end_x, end_y, 0),
            'current_position': (start_x, start_y, 0),
            'velocity': self._calculate_initial_velocity(config),
            'trajectory': self._generate_surface_trajectory(config)
        }
    
    def _calculate_initial_velocity(self, config: Dict[str, Any]) -> Tuple[float, float, float]:
        """计算初始速度"""
        speed_mean = np.mean(config['speed_range'])
        # 简化：假设沿直线运动
        return (speed_mean, 0, 0)  # 后续会根据实际轨迹调整
    
    def _generate_trajectory(self, config: Dict[str, Any]) -> np.ndarray:
        """生成目标轨迹"""
        # 简化实现：直线轨迹
        start = config['flight_paths'][0]['start']
        end = config['flight_paths'][0]['end']
        
        # 转换为ENU坐标
        start_enu = self.coord_transformer.wgs84_to_enu(*start)
        end_enu = self.coord_transformer.wgs84_to_enu(*end)
        
        # 生成轨迹点
        num_points = 100
        trajectory = np.linspace(start_enu, end_enu, num_points)
        return trajectory
    
    def _generate_surface_trajectory(self, config: Dict[str, Any]) -> np.ndarray:
        """生成水面目标轨迹"""
        start = config['routes'][0]['start']
        end = config['routes'][0]['end']
        
        # 转换为ENU坐标
        start_enu = self.coord_transformer.wgs84_to_enu(start[0], start[1], 0)
        end_enu = self.coord_transformer.wgs84_to_enu(end[0], end[1], 0)
        
        # 生成轨迹点
        num_points = 50
        trajectory = np.linspace(start_enu, end_enu, num_points)
        return trajectory
    
    def update_target_positions(self, time_step: float):
        """更新目标位置"""
        for target_type in ['airborne', 'surface']:
            for target in self.targets[target_type]:
                self._update_single_target(target, time_step)
    
    def _update_single_target(self, target: Dict[str, Any], time_step: float):
        """更新单个目标位置"""
        # 简化实现：沿预定轨迹移动
        current_pos = np.array(target['current_position'])
        trajectory = target['trajectory']
        
        # 找到最近轨迹点并前进
        distances = np.linalg.norm(trajectory - current_pos, axis=1)
        current_idx = np.argmin(distances)
        next_idx = min(current_idx + 1, len(trajectory) - 1)
        
        if next_idx > current_idx:
            direction = trajectory[next_idx] - trajectory[current_idx]
            distance = np.linalg.norm(direction)
            if distance > 0:
                direction = direction / distance
                speed = np.linalg.norm(target['velocity'])
                movement = direction * speed * time_step
                target['current_position'] = tuple(current_pos + movement)
    
    def get_targets_at_time(self, time: float) -> Dict[str, List[Dict[str, Any]]]:
        """获取指定时刻的目标状态"""
        # 简化实现：返回当前目标状态
        return self.targets
