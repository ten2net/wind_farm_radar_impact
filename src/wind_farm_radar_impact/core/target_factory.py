import pymeshlab
import numpy as np
from typing import Dict, Any, List, Tuple

class TargetFactory:
    """目标模型工厂类"""
    
    @staticmethod
    def create_target(config: Dict[str, Any]) -> List[Dict]:
        """创建目标配置"""
        target_config = config['targets']['turbine']
        
        target = {
            "model": target_config['model_path'],
            "unit": target_config['unit'],
            "location": target_config['location'],
            "rotation": [0, target_config['rotation_rate'], 0],
            "rotation_rate": (0, 0, 0),
            "speed": (0, 0, 0),
        }
        
        return [target]
    
    @staticmethod
    def load_model_geometry(model_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """加载模型几何数据"""
        ms = pymeshlab.MeshSet()
        ms.load_new_mesh(model_path)
        t_mesh = ms.current_mesh()
        
        v_matrix = np.array(t_mesh.vertex_matrix())
        f_matrix = np.array(t_mesh.face_matrix())
        
        return v_matrix, f_matrix
