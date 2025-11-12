import numpy as np
from pyproj import Transformer
from typing import Tuple, List, Dict, Any

class CoordinateTransformer:
    """坐标转换器（WGS84与局部坐标系转换）"""
    
    def __init__(self, reference_point: Tuple[float, float]):
        """
        初始化坐标转换器
        
        参数:
            reference_point: 参考点 (经度, 纬度)
        """
        self.ref_lon, self.ref_lat = reference_point
        
        # 创建坐标转换器
        self.transformer_to_enu = Transformer.from_crs(
            "EPSG:4326",  # WGS84
            f"+proj=tmerc +lat_0={self.ref_lat} +lon_0={self.ref_lon} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
            always_xy=True
        )
        
        self.transformer_to_wgs84 = Transformer.from_crs(
            f"+proj=tmerc +lat_0={self.ref_lat} +lon_0={self.ref_lon} +k=1 +x_0=0 +y_0=0 +ellps=WGS84 +units=m +no_defs",
            "EPSG:4326",
            always_xy=True
        )
    
    def wgs84_to_enu(self, lon: float, lat: float, alt: float = 0) -> Tuple[float, float, float]:
        """WGS84坐标转局部ENU坐标"""
        x, y = self.transformer_to_enu.transform(lon, lat)
        return x, y, alt
    
    def enu_to_wgs84(self, x: float, y: float, z: float = 0) -> Tuple[float, float, float]:
        """局部ENU坐标转WGS84坐标"""
        lon, lat = self.transformer_to_wgs84.transform(x, y)
        return lon, lat, z
    
    def batch_wgs84_to_enu(self, coordinates: List[Tuple[float, float, float]]) -> np.ndarray:
        """批量坐标转换"""
        enu_coords = []
        for lon, lat, alt in coordinates:
            x, y, z = self.wgs84_to_enu(lon, lat, alt)
            enu_coords.append([x, y, z])
        return np.array(enu_coords)
