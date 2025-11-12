from enum import Enum
from dataclasses import dataclass
from typing import Dict, Any, Optional
import numpy as np

class SignalProcessingLevel(Enum):
    """信号处理级别"""
    BASIC = "basic"
    STANDARD = "standard" 
    ADVANCED = "advanced"

class CFARType(Enum):
    """CFAR检测类型"""
    CA_1D = "ca_1d"
    CA_2D = "ca_2d" 
    OS_1D = "os_1d"
    OS_2D = "os_2d"

class DOAType(Enum):
    """DOA估计算法类型"""
    MUSIC = "music"
    ROOT_MUSIC = "root_music"
    ESPRIT = "esprit"
    BARTLETT = "bartlett"
    CAPON = "capon"

@dataclass
class SignalProcessingConfig:
    """信号处理配置"""
    level: SignalProcessingLevel = SignalProcessingLevel.STANDARD
    cfar_type: CFARType = CFARType.CA_2D
    doa_type: DOAType = DOAType.MUSIC
    cfar_params: Dict[str, Any] = None
    doa_params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.cfar_params is None:
            self.cfar_params = {
                'guard': [2, 2],
                'trailing': [10, 10], 
                'pfa': 1e-6
            }
        if self.doa_params is None:
            self.doa_params = {
                'spacing': 0.5,
                'scanangles': np.arange(-90, 91, 1)
            }
    
    def to_dict(self) -> Dict[str, Any]:
        """将配置转换为字典"""
        return {
            'level': self.level.value,
            'cfar_type': self.cfar_type.value,
            'doa_type': self.doa_type.value,
            'cfar_params': self.cfar_params,
            'doa_params': self.doa_params
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'SignalProcessingConfig':
        """从字典创建配置"""
        return cls(
            level=SignalProcessingLevel(config_dict.get('level', 'standard')),
            cfar_type=CFARType(config_dict.get('cfar_type', 'ca_2d')),
            doa_type=DOAType(config_dict.get('doa_type', 'music')),
            cfar_params=config_dict.get('cfar_params'),
            doa_params=config_dict.get('doa_params')
        )


def get_default_signal_processing_config() -> SignalProcessingConfig:
    """获取默认信号处理配置
    
    Returns:
        SignalProcessingConfig: 默认信号处理配置对象
    """
    return SignalProcessingConfig()


def get_basic_signal_processing_config() -> SignalProcessingConfig:
    """获取基本信号处理配置（仅距离处理）
    
    Returns:
        SignalProcessingConfig: 基本信号处理配置对象
    """
    return SignalProcessingConfig(level=SignalProcessingLevel.BASIC)


def get_standard_signal_processing_config() -> SignalProcessingConfig:
    """获取标准信号处理配置（距离-多普勒处理）
    
    Returns:
        SignalProcessingConfig: 标准信号处理配置对象
    """
    return SignalProcessingConfig(level=SignalProcessingLevel.STANDARD)


def get_advanced_signal_processing_config(
    cfar_type: CFARType = CFARType.CA_2D,
    doa_type: DOAType = DOAType.MUSIC,
    cfar_params: Optional[Dict[str, Any]] = None,
    doa_params: Optional[Dict[str, Any]] = None
) -> SignalProcessingConfig:
    """获取高级信号处理配置（CFAR检测 + DOA估计）
    
    Args:
        cfar_type: CFAR检测类型，默认为CA_2D
        doa_type: DOA估计算法类型，默认为MUSIC
        cfar_params: CFAR参数，如果为None则使用默认值
        doa_params: DOA参数，如果为None则使用默认值
    
    Returns:
        SignalProcessingConfig: 高级信号处理配置对象
    """
    return SignalProcessingConfig(
        level=SignalProcessingLevel.ADVANCED,
        cfar_type=cfar_type,
        doa_type=doa_type,
        cfar_params=cfar_params,
        doa_params=doa_params
    )


def get_signal_processing_config_by_name(config_name: str) -> SignalProcessingConfig:
    """根据配置名称获取预定义的信号处理配置
    
    Args:
        config_name: 配置名称，可选值: 'basic', 'standard', 'advanced', 
                    'advanced_ca', 'advanced_os', 'high_performance'
    
    Returns:
        SignalProcessingConfig: 对应的信号处理配置对象
    
    Raises:
        ValueError: 当配置名称不支持时
    """
    configs = {
        'basic': get_basic_signal_processing_config,
        'standard': get_standard_signal_processing_config,
        'advanced': get_advanced_signal_processing_config,
        'advanced_ca': lambda: get_advanced_signal_processing_config(
            cfar_type=CFARType.CA_2D
        ),
        'advanced_os': lambda: get_advanced_signal_processing_config(
            cfar_type=CFARType.OS_2D,
            cfar_params={'guard': [2, 2], 'trailing': [8, 8], 'pfa': 1e-6, 'k': 12}
        ),
        'high_performance': lambda: get_advanced_signal_processing_config(
            cfar_type=CFARType.OS_2D,
            doa_type=DOAType.ROOT_MUSIC,
            cfar_params={'guard': [3, 3], 'trailing': [12, 12], 'pfa': 1e-7, 'k': 18},
            doa_params={'spacing': 0.5, 'scanangles': np.arange(-90, 91, 0.5)}
        )
    }
    
    if config_name not in configs:
        raise ValueError(f"不支持的配置名称: {config_name}。支持的值: {list(configs.keys())}")
    
    return configs[config_name]()