"""
风电场雷达探测影响分析模块

该模块使用radarsimpy进行雷达仿真，分析风电场对雷达目标探测的影响。

::

    ██████╗  █████╗ ██████╗  █████╗ ██████╗ ███████╗██╗███╗   ███╗██╗  ██╗
    ██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔══██╗██╔════╝██║████╗ ████║╚██╗██╔╝
    ██████╔╝███████║██║  ██║███████║██████╔╝███████╗██║██╔████╔██║ ╚███╔╝ 
    ██╔══██╗██╔══██║██║  ██║██╔══██║██╔══██╗╚════██║██║██║╚██╔╝██║ ██╔██╗ 
    ██║  ██║██║  ██║██████╔╝██║  ██║██║  ██║███████║██║██║ ╚═╝ ██║██╔╝ ██╗
    ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚══════╝╚═╝╚═╝     ╚═╝╚═╝  ╚═╝

"""

import numpy as np
import pandas as pd
import time
import json
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union
import warnings
from scipy.constants import speed_of_light
from scipy.signal import find_peaks
from scipy import signal
from scipy import linalg
import os

# 尝试导入radarsimpy，如果失败则提供替代方案
from radarsimpy.simulator import sim_radar
from radarsimpy.processing import range_fft, doppler_fft, range_doppler_fft

plt.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei'] 微软雅黑 等
plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题

@dataclass
class WindTurbine:
    """风力发电机数据类"""
    id: int
    location: Tuple[float, float, float]  # (x, y, z) 单位: 米
    tower_model: str = "data/wind_turbine_models/wind_turbine_tower.stl"
    rotor_model: str = "data/wind_turbine_models/wind_turbine_rotor.stl"
    height: float = 80.0  # 塔筒高度
    rotation_rate: float = 100.0  # 旋转速度 (rad/s)
    
    @property
    def range_to_radar(self, radar_location=(0, 0, 0)) -> float:
        """计算到雷达的距离"""
        radar_pos = np.array(radar_location)
        turbine_pos = np.array(self.location)
        return np.linalg.norm(turbine_pos - radar_pos) # type: ignore
    
    @property
    def rotor_location(self) -> Tuple[float, float, float]:
        """计算风轮位置（塔筒顶部）"""
        return (self.location[0], self.location[1], self.location[2] + self.height)

class WindFarmImpactAnalyzer:
    """
    风电场雷达探测影响分析器
    
    该类使用radarsimpy进行雷达仿真，分析风电场对雷达目标探测的影响，
    提供完整的指标计算和结果分析功能。
    """
    
    def __init__(self, radar_system, radar_location=(0, 0, 0)):
        """
        初始化分析器
        
        Parameters:
        -----------
        radar_system : object
            radarsimpy雷达系统对象
        radar_location : tuple
            雷达位置 (x, y, z) 单位: 米
        """
            
        self.radar_system = radar_system
        self.radar_params = self.get_current_radar_params()
        
        self.radar_location = np.array(radar_location)
        self.turbines = []  # 风机列表
        self.results = []   # 分析结果列表
        self._simulation_cache = {}  # 仿真结果缓存
        
    def get_current_radar_params(self) -> Dict:
        params = {}

        # 获取基本参数
        radar_prop = self.radar_system.radar_prop  # type: ignore
        params['beam_az'] = radar_prop['transmitter'].txchannel_prop["az_angles"]
        params['beam_el'] = radar_prop['transmitter'].txchannel_prop["el_angles"]

        params['gain'] = radar_prop['receiver'].rxchannel_prop["antenna_gains"]

        params['bandwidth'] = radar_prop['transmitter'].waveform_prop["bandwidth"]
        params['frequency'] = radar_prop['transmitter'].waveform_prop["f"]

        params['pulse_width'] = radar_prop['transmitter'].waveform_prop["pulse_length"]
        prp = radar_prop['transmitter'].waveform_prop["prp"][0]
        prf = 1 / prp
        params['prf'] = prf
        params['tx_power'] = radar_prop['transmitter'].rf_prop["tx_power"]

        # 计算波长 - 使用中心频率而不是平均频率
        center_freq = np.mean(params['frequency'])
        wavelength = speed_of_light / center_freq
        pulses = radar_prop['transmitter'].waveform_prop["pulses"]

        # 正确的速度分辨率计算
        params['pulses'] = pulses
        params['velocity_resolution'] = wavelength * prf / (2 * pulses)

        # 其他参数
        params['range_resolution'] = speed_of_light / (2 * params['bandwidth'])
        params['max_unambiguous_range'] = speed_of_light / (2 * prf)
        params['max_unambiguous_velocity'] = wavelength * prf / 4

        # 添加采样率和采样点数
        params['sampling_rate'] = radar_prop['receiver'].bb_prop["fs"]
        # type: ignore
        params['samples_per_pulse'] = self.radar_system.sample_prop["samples_per_pulse"] # type: ignore

        # 添加中心频率和波长
        params['center_frequency'] = center_freq
        params['wavelength'] = wavelength
        return params         
        
    def add_turbine(self, location: Tuple[float, float, float], 
                   tower_model: str ="data/wind_turbine_models/wind_turbine_tower.stl",
                   rotor_model: str = "data/wind_turbine_models/wind_turbine_rotor.stl",
                   height: float = 80.0,
                   rotation_rate: float = 100.0) -> int:
        """
        添加风机到风电场
        
        Parameters:
        -----------
        location : tuple
            风机位置 (x, y, z) 单位: 米
        tower_model : str
            塔筒模型文件路径
        rotor_model : str
            风轮模型文件路径
        height : float
            塔筒高度 单位: 米
        rotation_rate : float
            风轮旋转速度 单位: rad/s
            
        Returns:
        --------
        turbine_id : int
            风机的唯一ID
        """
        turbine_id = len(self.turbines)
        turbine = WindTurbine(
            id=turbine_id,
            location=location,
            tower_model=tower_model,
            rotor_model=rotor_model,
            height=height,
            rotation_rate=rotation_rate
        )
        self.turbines.append(turbine)
        return turbine_id
    
    def create_wind_farm_grid(self, center_location: Tuple[float, float, float], 
                            rows: int, cols: int, spacing: float = 200.0):
        """
        创建规则排列的风电场
        
        Parameters:
        -----------
        center_location : tuple
            风电场中心位置 (x, y, z) 单位: 米
        rows : int
            行数
        cols : int
            列数
        spacing : float
            风机间距 单位: 米
        """
        center_x, center_y, center_z = center_location
        
        for i in range(rows):
            for j in range(cols):
                x = center_x + (j - cols/2 + 0.5) * spacing
                y = center_y + (i - rows/2 + 0.5) * spacing
                location = (x, y, center_z)
                
                self.add_turbine(location=location)
        
        print(f"创建了 {rows}×{cols} 的风电场，共 {len(self.turbines)} 个风机")
    
    def _create_turbine_targets(self, turbine_ids: Optional[List[int]] = None, 
                               timestamp: float = 0.0) -> List[Dict]:
        """
        创建指定风机的雷达目标列表
        
        Parameters:
        -----------
        turbine_ids : list or None
            指定的风机ID列表，None表示所有风机
        timestamp : float
            时间戳，用于计算风轮旋转角度
            
        Returns:
        --------
        turbine_targets : list
            风机目标字典列表
        """
        if turbine_ids is None:
            turbine_ids = range(len(self.turbines)) # type: ignore
        
        turbine_targets = []
        
        for turbine_id in turbine_ids: # type: ignore
            turbine = self.turbines[turbine_id]
            
            # 塔筒目标（不旋转）
            tower_target = {
                "model": turbine.tower_model,
                "unit": "m",
                "location": turbine.location,
                "rotation": [0, 0, 0],
                "rotation_rate": (0, 0, 0)
            }
            
            # 风轮目标（旋转）
            rotor_target = {
                "model": turbine.rotor_model,
                "unit": "m",
                "location": turbine.rotor_location,
                "rotation": [0, -turbine.rotation_rate * timestamp, 0],
                "rotation_rate": (0, 0, 0)
            }
            
            # turbine_targets.extend([tower_target, rotor_target]) # 先不要塔筒，计算慢
            turbine_targets.extend([rotor_target])
        
        return turbine_targets
    
    def _simulate_scenario(self, targets: List[Dict], scenario_name: str, 
                         density: float = 0.2) -> np.ndarray:
        """
        仿真单个场景
        
        Parameters:
        -----------
        targets : list
            目标列表
        scenario_name : str
            场景名称，用于缓存
        density : float
            仿真密度
            
        Returns:
        --------
        data : np.ndarray
            仿真数据
        """
        # 检查缓存
        cache_key = f"{scenario_name}_{density}"
        if cache_key in self._simulation_cache:
            return self._simulation_cache[cache_key]
        
        # 执行仿真
        data = sim_radar(
            radar=self.radar_system,
            targets=targets,
            density=density
        )
        
        # 缓存结果
        self._simulation_cache[cache_key] = data["baseband"] + data["noise"]
        return data["baseband"] + data["noise"]
    
    def simulate_scenarios(self, point_target: Dict, 
                         turbine_ids: Optional[List[int]] = None,
                         density: float = 0.2) -> Dict[str, np.ndarray]:
        """
        仿真三种场景：只有目标、只有风机、目标+风机
        
        Parameters:
        -----------
        point_target : dict
            点目标参数，包含location、speed、rcs等
        turbine_ids : list or None
            指定的风机ID列表，None表示所有风机
        density : float
            仿真密度
            
        Returns:
        --------
        scenario_data : dict
            包含三种场景仿真数据的字典
        """
        # 获取时间戳
        timestamp = self.radar_system.time_prop.get("timestamp", 0.0)
        
        # 创建目标列表
        turbine_targets = self._create_turbine_targets(turbine_ids, timestamp)
        turbine_targets=turbine_targets[:2] #测试时只用两个，多了cuda内存不够
        
        print(f"开始仿真，风机数量: {len(turbine_targets)//2}，目标位置: {point_target['location']}")
        
        scenario_data = {}
        simulation_times = {}
        
        # 场景1: 只有目标
        print("仿真场景1: 只有目标")
        tic = time.time()
        scenario_data['target_only'] = self._simulate_scenario(
            [point_target], "target_only", density
        )
        simulation_times['target_only'] = time.time() - tic
        
        # 场景2: 只有风机
        print("仿真场景2: 只有风机")
        tic = time.time()
        scenario_data['turbine_only'] = self._simulate_scenario(
            turbine_targets, "turbine_only", density
        )
        simulation_times['turbine_only'] = time.time() - tic
        
        # 场景3: 目标+风机
        print("仿真场景3: 目标+风机")
        tic = time.time()
        combined_targets = turbine_targets + [point_target]
        scenario_data['combined'] = self._simulate_scenario(
            combined_targets, "combined", density
        )
        simulation_times['combined'] = time.time() - tic
        
        scenario_data['simulation_times'] = simulation_times
        
        return scenario_data
    
    def extract_signal_power(self, data: np.ndarray, target_range: float,
                           target_doppler_bin: Optional[int] = None,
                           search_window: int = 5) -> Tuple[float, int, int]:
        """
        从雷达数据中提取目标信号功率
        
        Parameters:
        -----------
        data : np.ndarray
            雷达回波数据，形状为 [channels, pulses, adc_samples]
        target_range : float
            目标距离（米）
        target_doppler_bin : int or None
            目标多普勒门索引，如果为None则自动搜索
        search_window : int
            搜索窗口大小
            
        Returns:
        --------
        target_power : float
            目标信号功率
        doppler_bin : int
            目标所在多普勒门索引
        range_bin : int
            目标所在距离门索引
        """
        # 计算每个脉冲的采样点数
        # type: ignore
        samples_per_pulse = self.radar_system.sample_prop["samples_per_pulse"] # type: ignore
        # type: ignore
        pulses = self.radar_system.radar_prop["transmitter"].waveform_prop["pulses"] # type: ignore
        
        range_window = signal.windows.hamming(samples_per_pulse, sym=True)
        dop_window = signal.windows.hamming(pulses, sym=True)        
        # 使用radarsimpy.processing进行距离-多普勒处理
        rd_map = range_doppler_fft(
            data,
            rwin=range_window ,
            dwin=dop_window,
            rn=samples_per_pulse, # type: ignore
            dn=pulses
            )  
        
        # 计算目标距离门索引
        speed_of_light = 3e8
        range_bin = int((2 * target_range * self.radar_params["sampling_rate"]) / speed_of_light)
        range_bin = min(range_bin, rd_map.shape[2] - 1)
        
        # 如果未指定多普勒门，自动搜索最强信号
        if target_doppler_bin is None:
            # 在目标距离门附近搜索
            range_start = max(0, range_bin - search_window // 2)
            range_end = min(rd_map.shape[2], range_bin + search_window // 2 + 1)
            
            # 在整个多普勒维搜索最大功率
            search_region = np.abs(rd_map[:, :, range_start:range_end])
            
            # 对多通道数据进行非相干积累
            if search_region.ndim > 3:  # 多通道情况
                search_power = np.sum(search_region, axis=0)  # 积累所有通道
            else:
                search_power = search_region[0]  # 单通道，取第一个通道
            
            # 找到最大功率的位置
            max_idx = np.unravel_index(np.argmax(search_power), search_power.shape)
            target_doppler_bin = max_idx[0] # type: ignore
            refined_range_bin = range_start + max_idx[1]
        else:
            refined_range_bin = range_bin
        
        # 提取目标信号功率（对多通道进行非相干积累）
        if rd_map.ndim > 3:  # 多通道
            target_signal = rd_map[:, target_doppler_bin, refined_range_bin]
            target_power = np.sum(np.abs(target_signal)**2)
        else:  # 单通道
            target_signal = rd_map[0, target_doppler_bin, refined_range_bin]
            target_power = np.abs(target_signal)**2
        
        return target_power, target_doppler_bin, refined_range_bin # type: ignore
    
    def analyze_range_doppler_profile(self, data: np.ndarray, target_range: float,
                                    range_window: int = 10) -> Dict:
        """
        分析目标距离门的多普勒剖面
        
        Parameters:
        -----------
        data : np.ndarray
            雷达回波数据
        target_range : float
            目标距离（米）
        range_window : int
            距离门窗口大小
            
        Returns:
        --------
        profile_info : dict
            多普勒剖面信息
        """
        # 生成距离-多普勒图
        rd_map = range_doppler_fft(data)
        
        # 计算目标距离门
        speed_of_light = 3e8
        range_bin = int((2 * target_range * self.radar_params["sampling_rate"]) / speed_of_light)
        
        # 提取多普勒剖面
        range_start = max(0, range_bin - range_window // 2)
        range_end = min(rd_map.shape[2], range_bin + range_window // 2 + 1)
        
        # 多通道非相干积累
        if rd_map.ndim > 3:
            doppler_profile = np.sum(np.abs(rd_map[:, :, range_start:range_end])**2, axis=(0, 2))
        else:
            doppler_profile = np.sum(np.abs(rd_map[0, :, range_start:range_end])**2, axis=1)
        
        # 分析多普勒剖面
        peak_power = np.max(doppler_profile)
        peak_doppler_bin = np.argmax(doppler_profile)
        noise_floor = np.median(doppler_profile)
        snr_db = 10 * np.log10(peak_power / noise_floor) if noise_floor > 0 else float('inf')
        
        # 检测多个峰值
        peaks, properties = find_peaks(doppler_profile, height=noise_floor*2, distance=5)
        
        profile_info = {
            'doppler_profile': doppler_profile,
            'peak_power': peak_power,
            'peak_doppler_bin': peak_doppler_bin,
            'noise_floor': noise_floor,
            'snr_db': snr_db,
            'detected_peaks': peaks,
            'peak_heights': properties['peak_heights'] if len(peaks) > 0 else [],
            'range_bin': range_bin
        }
        
        return profile_info
    
    def calculate_impact_metrics(self, scenario_data: Dict, target_location: Tuple[float, float, float],
                               turbine_ids: Optional[List[int]] = None) -> Dict:
        """
        计算风电场对目标探测的影响指标（添加信号功率分贝处理）
        
        Parameters:
        -----------
        scenario_data : dict
            三种场景的仿真数据
        target_location : tuple
            目标位置 (x, y, z)
        turbine_ids : list or None
            参与计算的风机ID列表
            
        Returns:
        --------
        metrics : dict
            影响指标字典
        """
        target_range = np.linalg.norm(np.array(target_location) - self.radar_location)
        target_height = target_location[2]
        
        # 提取目标信号功率
        target_power_no_turbine, doppler_bin, _ = self.extract_signal_power(
            scenario_data['target_only'], target_range # type: ignore
        )
        
        target_power_with_turbine, _, _ = self.extract_signal_power(
            scenario_data['combined'], target_range, doppler_bin # type: ignore
        )
        
        # 提取风机杂波功率
        turbine_clutter_power, _, _ = self.extract_signal_power(
            scenario_data['turbine_only'], target_range, doppler_bin # type: ignore
        )
        
        # === 新增：信号功率分贝处理 ===
        def linear_to_db(linear_value, reference=1.0):
            """将线性功率值转换为分贝值"""
            if linear_value <= 0:
                return -np.inf
            return 10 * np.log10(linear_value / reference)
        
        # 计算信号功率的分贝值
        target_power_no_turbine_db = linear_to_db(target_power_no_turbine)
        target_power_with_turbine_db = linear_to_db(target_power_with_turbine)
        turbine_clutter_power_db = linear_to_db(turbine_clutter_power)
        # === 分贝处理结束 ===
        
        # 计算单个风机的影响（如果指定了风机ID）
        individual_impacts = {}
        if turbine_ids is not None and len(turbine_ids) > 1:
            for turbine_id in turbine_ids:
                # 仿真只有这个风机的情况
                single_turbine_targets = self._create_turbine_targets([turbine_id])
                single_turbine_data = sim_radar(
                    radar=self.radar_system,
                    targets=single_turbine_targets,
                    density=0.1  # 使用较低密度以加快计算
                )
                
                # 计算单个风机的影响
                single_turbine_power, _, _ = self.extract_signal_power(
                    single_turbine_data, target_range, doppler_bin # type: ignore
                )
                
                turbine = self.turbines[turbine_id]
                individual_impacts[turbine_id] = {
                    'turbine_range': turbine.range_to_radar,
                    'individual_clutter_power': single_turbine_power,
                    'individual_clutter_power_db': linear_to_db(single_turbine_power),  # 新增分贝值
                    'contribution_ratio': single_turbine_power / turbine_clutter_power if turbine_clutter_power > 0 else 0
                }
        
        # 计算各种指标
        power_reduction = target_power_no_turbine - target_power_with_turbine
        power_reduction_ratio = (power_reduction / target_power_no_turbine 
                               if target_power_no_turbine > 0 else 1.0)
        power_reduction_db = 10 * np.log10(
            target_power_no_turbine / target_power_with_turbine
        ) if target_power_with_turbine > 0 else float('inf')
        
        # 信干比（使用分贝值计算）
        sir_no_turbine_db = target_power_no_turbine_db - turbine_clutter_power_db if turbine_clutter_power_db > -np.inf else -np.inf
        sir_with_turbine_db = target_power_with_turbine_db - turbine_clutter_power_db if turbine_clutter_power_db > -np.inf else -np.inf
        sir_reduction_db = sir_no_turbine_db - sir_with_turbine_db if sir_with_turbine_db > -np.inf else np.inf
        
        # 检测概率估计（简化模型）
        def estimate_detection_probability(snr_linear, pfa=1e-6):
            """估计检测概率"""
            if snr_linear <= 0:
                return 0
            threshold = -np.log(pfa)
            return np.exp(-threshold / (1 + snr_linear))
        
        snr_no_turbine = target_power_no_turbine  # 简化假设
        snr_with_turbine = target_power_with_turbine
        
        pd_no_turbine = estimate_detection_probability(snr_no_turbine)
        pd_with_turbine = estimate_detection_probability(snr_with_turbine)
        pd_reduction = pd_no_turbine - pd_with_turbine
        
        # 综合影响率
        if pd_no_turbine > 0:
            comprehensive_impact = 0.6 * power_reduction_ratio + 0.4 * (pd_reduction / pd_no_turbine)
        else:
            comprehensive_impact = power_reduction_ratio
        
        # 构建结果字典
        metrics = {
            # 基本参数
            'target_range': target_range,
            'target_height': target_height,
            'num_turbines': len(self.turbines) if turbine_ids is None else len(turbine_ids),
            
            # 信号强度指标（线性值）- 保留原有字段
            'target_power_no_turbine': target_power_no_turbine,
            'target_power_with_turbine': target_power_with_turbine,
            'total_clutter_power': turbine_clutter_power,
            
            # === 新增：信号强度指标（分贝值）===
            'target_power_no_turbine_db': target_power_no_turbine_db,
            'target_power_with_turbine_db': target_power_with_turbine_db,
            'total_clutter_power_db': turbine_clutter_power_db,
            # === 新增结束 ===
            
            # 影响指标
            'power_reduction_db': power_reduction_db,
            'power_reduction_ratio': power_reduction_ratio,
            'sir_reduction_db': sir_reduction_db,  # 使用分贝值计算的信干比下降
            'pd_reduction': pd_reduction,
            'comprehensive_impact': comprehensive_impact,
            
            # 仿真信息
            'simulation_times': scenario_data.get('simulation_times', {}),
            
            # 单个风机影响（如果有）
            'individual_turbine_impacts': individual_impacts
        }
        
        return metrics
    
    def analyze_impact(self, target_location: Tuple[float, float, float],
                     turbine_ids: Optional[List[int]] = None,
                     density: float = 0.2) -> Dict:
        """
        分析风电场对指定目标的影响
        
        Parameters:
        -----------
        target_location : tuple
            目标位置 (x, y, z)
        turbine_ids : list or None
            指定的风机ID列表，None表示所有风机
        density : float
            仿真密度
            
        Returns:
        --------
        metrics : dict
            影响指标
        """
        print(f"分析风电场对目标 {target_location} 的影响")
        
        # 创建点目标
        point_target = {
            'location': target_location,
            'speed': (15, 0, 0),  # 默认速度
            'rcs': 10,           # 默认RCS
            'phase': 0
        }
        
        # 仿真三种场景
        scenario_data = self.simulate_scenarios(point_target, turbine_ids, density)
        
        # 计算影响指标
        metrics = self.calculate_impact_metrics(scenario_data, target_location, turbine_ids)
        
        # 保存结果
        result_entry = {
            'target_location': target_location,
            'turbine_ids': turbine_ids,
            'metrics': metrics,
            'timestamp': time.time()
        }
        
        self.results.append(result_entry)
        
        return metrics
    
    def analyze_multiple_targets(self, target_locations: List[Tuple[float, float, float]],
                               turbine_ids: Optional[List[int]] = None,
                               density: float = 0.2) -> List[Dict]:
        """
        分析风电场对多个目标的影响
        
        Parameters:
        -----------
        target_locations : list
            目标位置列表
        turbine_ids : list or None
            指定的风机ID列表
        density : float
            仿真密度
            
        Returns:
        --------
        all_metrics : list
            所有目标的指标列表
        """
        all_metrics = []
        
        for i, target_loc in enumerate(target_locations):
            print(f"\n分析目标 {i+1}/{len(target_locations)}: {target_loc}")
            
            metrics = self.analyze_impact(target_loc, turbine_ids, density)
            metrics['target_id'] = i
            metrics['target_location'] = target_loc
            
            all_metrics.append(metrics)
            
            # 打印进度
            print(f"完成目标 {i+1}/{len(target_locations)} - 综合影响率: {metrics['comprehensive_impact']:.3f}")
        
        return all_metrics
    
    def results_to_dataframe(self) -> pd.DataFrame:
        """
        将结果转换为pandas DataFrame（中文列名，添加分贝值列）
        
        Returns:
        --------
        df : pandas.DataFrame
            结果数据框（中文列名，包含分贝值）
        """
        if not self.results:
            print("警告: 没有可用的分析结果")
            return pd.DataFrame()
        
        # 提取主要指标
        rows = []
        for result in self.results:
            metrics = result['metrics']
            target_loc = result['target_location']
            
            row = {
                '目标ID': metrics.get('target_id', len(rows)),
                '目标X坐标': target_loc[0],
                '目标Y坐标': target_loc[1],
                '目标Z坐标': target_loc[2],
                '目标距离': metrics['target_range'],
                '目标高度': metrics['target_height'],
                '风机数量': metrics['num_turbines'],
                
                # 信号强度指标（线性值）- 保留原有字段
                '无风机信号功率': metrics['target_power_no_turbine'],
                '有风机信号功率': metrics['target_power_with_turbine'],
                '杂波功率': metrics['total_clutter_power'],
                
                # === 新增：信号强度指标（分贝值）===
                '无风机信号功率_dB': metrics.get('target_power_no_turbine_db', -np.inf),
                '有风机信号功率_dB': metrics.get('target_power_with_turbine_db', -np.inf),
                '杂波功率_dB': metrics.get('total_clutter_power_db', -np.inf),
                # === 新增结束 ===
                
                '功率下降dB': metrics['power_reduction_db'],
                '功率下降比': metrics['power_reduction_ratio'],
                '信干比下降dB': metrics['sir_reduction_db'],
                '检测概率下降': metrics['pd_reduction'],
                '综合影响率': metrics['comprehensive_impact'],
                '仿真时间_只有目标': metrics['simulation_times'].get('target_only', 0),
                '仿真时间_只有风机': metrics['simulation_times'].get('turbine_only', 0),
                '仿真时间_目标加风机': metrics['simulation_times'].get('combined', 0)
            }
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # 添加额外的中文描述列
        if not df.empty:
            # 添加影响等级描述
            df['影响等级'] = df['综合影响率'].apply(
                lambda x: '轻微' if x < 0.1 else '中等' if x < 0.3 else '显著' if x < 0.5 else '严重'
            )
            
            # 添加功率下降等级描述
            df['功率下降等级'] = df['功率下降dB'].apply(
                lambda x: '轻微' if x < 3 else '中等' if x < 6 else '显著' if x < 10 else '严重'
            )
            
        # 定义需要保留3位小数的列
        float_columns_3decimals = [
            '目标距离', '目标高度',
            '无风机信号功率', '有风机信号功率', '杂波功率',
            '无风机信号功率_dB', '有风机信号功率_dB', '杂波功率_dB',  # 新增分贝值列
            '功率下降dB', '功率下降比', '信干比下降dB', '检测概率下降', '综合影响率',
            '仿真时间_只有目标', '仿真时间_只有风机', '仿真时间_目标加风机'
        ]  
        # 只处理存在的列
        existing_float_columns = [col for col in float_columns_3decimals if col in df.columns]
        
        # 对数值列保留3位小数
        for col in existing_float_columns:
            df[col] = df[col].round(3)                  
        return df    
    
    def save_results(self, filename_prefix: str = "风电场影响分析"):
        """
        保存分析结果（中文文件名和列名）
        
        Parameters:
        -----------
        filename_prefix : str
            文件名前缀（中文）
        """
        # 保存为CSV（UTF-8编码，支持中文）
        df = self.results_to_dataframe()
        if not df.empty:
            csv_filename = f"{filename_prefix}.csv"
            df.to_csv(csv_filename, index=False, encoding='utf-8-sig')  # 使用utf-8-sig支持Excel打开
            print(f"结果已保存为CSV: {csv_filename}")
        
        # 保存为Excel（包含多个工作表，中文列名）
        try:
            excel_filename = f"{filename_prefix}.xlsx"
            with pd.ExcelWriter(excel_filename, engine='openpyxl') as writer:
                # 主要结果
                df.to_excel(writer, sheet_name='主要指标', index=False)
                
                # 单个风机影响（如果有）
                if self.results and 'individual_turbine_impacts' in self.results[0]['metrics']:
                    individual_data = []
                    for result in self.results:
                        impacts = result['metrics']['individual_turbine_impacts']
                        for turbine_id, impact in impacts.items():
                            row = {
                                '目标距离': result['metrics']['target_range'],
                                '风机ID': turbine_id,
                                '风机距离': impact['turbine_range'],
                                '单个风机杂波功率': impact['individual_clutter_power'],
                                '单个风机杂波功率_dB': impact.get('individual_clutter_power_db', -np.inf),  # 新增分贝值
                                '贡献比例': impact['contribution_ratio']
                            }
                            individual_data.append(row)
                    
                    if individual_data:
                        individual_df = pd.DataFrame(individual_data)
                        individual_df.to_excel(writer, sheet_name='单个风机影响', index=False)
                
                # 风机信息
                turbine_data = []
                for turbine in self.turbines:
                    turbine_data.append({
                        '风机ID': turbine.id,
                        '位置X': turbine.location[0],
                        '位置Y': turbine.location[1],
                        '位置Z': turbine.location[2],
                        '距雷达距离': turbine.range_to_radar
                    })
                
                turbine_df = pd.DataFrame(turbine_data)
                turbine_df.to_excel(writer, sheet_name='风机信息', index=False)
            
            print(f"结果已保存为Excel: {excel_filename}")
            
        except ImportError:
            print("警告: 未安装openpyxl，无法保存为Excel格式")
        
        # 保存详细结果为JSON
        json_filename = f"{filename_prefix}_detailed.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            # 转换numpy类型为Python原生类型
            def convert_to_serializable(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return obj.item()
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items()}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                else:
                    return obj
            
            serializable_results = convert_to_serializable(self.results)
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        print(f"详细结果已保存为JSON: {json_filename}")
    
    def generate_summary_report(self) -> Dict:
        """
        生成分析摘要报告
        
        Returns:
        --------
        summary : dict
            摘要信息
        """
        if not self.results:
            print("没有可用的分析结果")
            return {}
        
        df = self.results_to_dataframe()
        
        summary = {
            'analysis_time': time.strftime("%Y-%m-%d %H:%M:%S"),
            'num_turbines': len(self.turbines),
            'num_targets': len(self.results),
        }
        
        if not df.empty:
            # 基本统计
            summary.update({
                'avg_power_reduction_db': df['功率下降dB'].mean(),
                'std_power_reduction_db': df['功率下降dB'].std(),
                'avg_power_reduction_ratio': df['功率下降比'].mean(),
                'std_power_reduction_ratio': df['功率下降比'].std(),
                'avg_sir_reduction_db': df['信干比下降dB'].mean(),
                'std_sir_reduction_db': df['信干比下降dB'].std(),
                'avg_comprehensive_impact': df['综合影响率'].mean(),
                'std_comprehensive_impact': df['综合影响率'].std(),
            })
            
            # 影响等级统计
            if '影响等级' in df.columns:
                level_counts = df['影响等级'].value_counts()
                summary['impact_level_distribution'] = level_counts.to_dict()
            
            # 仿真时间统计
            total_time = df[['仿真时间_只有目标', '仿真时间_只有风机', 
                            '仿真时间_目标加风机']].sum().sum()
            summary['total_simulation_time'] = total_time
            summary['avg_simulation_time_per_target'] = total_time / len(self.results)
        
        return summary
    
    def plot_results(self, save_path: Optional[str] = None):
        """
        绘制分析结果图表（中文标签，使用分贝值）
        
        Parameters:
        -----------
        save_path : str or None
            图表保存路径，None则不保存
        """
        if not self.results:
            print("没有可用的分析结果")
            return
        
        df = self.results_to_dataframe()
        
        # 设置中文字体（确保系统支持中文显示）
        # plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
        # plt.rcParams['axes.unicode_minus'] = False
        
        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(3, 2, figure=fig)
        
        # 1. 信号功率与目标距离的关系（使用分贝值）
        ax1 = fig.add_subplot(gs[0, 0])
        
        # 检查是否包含分贝值列，如果没有则使用线性值
        if '无风机信号功率_dB' in df.columns and '有风机信号功率_dB' in df.columns:
            # 使用分贝值
            scatter1 = ax1.scatter(df['目标距离'], df['无风机信号功率_dB'], 
                                c=df['无风机信号功率_dB'], cmap='viridis', alpha=0.7, s=60, label='无风机')
            scatter2 = ax1.scatter(df['目标距离'], df['有风机信号功率_dB'], 
                                c=df['有风机信号功率_dB'], cmap='plasma', alpha=0.7, s=60, label='有风机')
            ylabel = '信号功率 (dB)'
        else:
            # 回退到线性值
            scatter1 = ax1.scatter(df['目标距离'], df['无风机信号功率'], 
                                c=df['无风机信号功率'], cmap='viridis', alpha=0.7, s=60, label='无风机')
            scatter2 = ax1.scatter(df['目标距离'], df['有风机信号功率'], 
                                c=df['有风机信号功率'], cmap='plasma', alpha=0.7, s=60, label='有风机')
            ylabel = '信号功率'
        
        ax1.set_xlabel('目标距离 (米)')
        ax1.set_ylabel(ylabel)
        ax1.set_title('目标距离 vs 信号功率')
        ax1.grid(True, alpha=0.3)
        ax1.legend()
        plt.colorbar(scatter1, ax=ax1, label=ylabel)
        
        # 2. 功率下降分布
        ax2 = fig.add_subplot(gs[0, 1])
        n, bins, patches = ax2.hist(df['功率下降dB'], bins=20, alpha=0.7, 
                                edgecolor='black', color='skyblue')
        ax2.set_xlabel('功率下降 (dB)')
        ax2.set_ylabel('目标数量')
        ax2.set_title('功率下降分布')
        ax2.grid(True, alpha=0.3)
        
        # 在柱状图上添加数值标签
        for i, (count, patch) in enumerate(zip(n, patches)): # type: ignore
            if count > 0:
                ax2.text(patch.get_x() + patch.get_width()/2, count, 
                        int(count), ha='center', va='bottom') # type: ignore
        
        # 3. 影响等级饼图
        ax3 = fig.add_subplot(gs[1, 0])
        if '影响等级' in df.columns:
            level_counts = df['影响等级'].value_counts()
            colors = ['lightgreen', 'gold', 'orange', 'red']
            wedges, texts, autotexts = ax3.pie(level_counts.values,  # type: ignore
                                            labels=level_counts.index,  # type: ignore
                                            autopct='%1.1f%%', 
                                            startangle=90,
                                            colors=colors[:len(level_counts)])
            ax3.set_title('影响等级分布')
            
            # 美化百分比文本
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
        else:
            ax3.text(0.5, 0.5, '无影响等级数据', ha='center', va='center', 
                    transform=ax3.transAxes, fontsize=12)
            ax3.set_title('影响等级分布')
        
        # 4. 信干比下降与距离的关系
        ax4 = fig.add_subplot(gs[1, 1])
        scatter2 = ax4.scatter(df['目标距离'], df['信干比下降dB'], 
                            c=df['信干比下降dB'], cmap='plasma', alpha=0.7, s=60)
        ax4.set_xlabel('目标距离 (米)')
        ax4.set_ylabel('信干比下降 (dB)')
        ax4.set_title('目标距离 vs 信干比下降')
        ax4.grid(True, alpha=0.3)
        plt.colorbar(scatter2, ax=ax4, label='信干比下降 (dB)')
        
        # 5. 目标高度与综合影响率的关系
        ax5 = fig.add_subplot(gs[2, 0])
        scatter3 = ax5.scatter(df['目标高度'], df['综合影响率'], 
                            c=df['目标距离'], cmap='viridis', alpha=0.7, s=60)
        ax5.set_xlabel('目标高度 (米)')
        ax5.set_ylabel('综合影响率')
        ax5.set_title('目标高度 vs 综合影响率')
        ax5.grid(True, alpha=0.3)
        plt.colorbar(scatter3, ax=ax5, label='目标距离 (米)')
        
        # 6. 仿真时间分布
        ax6 = fig.add_subplot(gs[2, 1])
        simulation_times = [
            df['仿真时间_只有目标'].sum(),
            df['仿真时间_只有风机'].sum(),
            df['仿真时间_目标加风机'].sum()
        ]
        labels = ['只有目标', '只有风机', '目标+风机']
        colors = ['lightblue', 'lightcoral', 'lightgreen']
        
        bars = ax6.bar(labels, simulation_times, color=colors, alpha=0.7, edgecolor='black')
        ax6.set_xlabel('仿真场景')
        ax6.set_ylabel('总仿真时间 (秒)')
        ax6.set_title('各场景仿真时间对比')
        ax6.grid(True, alpha=0.3, axis='y')
        
        # 在柱状图上添加数值
        for bar, time_val in zip(bars, simulation_times):
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height + max(simulation_times)*0.01,
                    f'{time_val:.1f}s', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', 
                    facecolor='white', edgecolor='none')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
        
        return fig
    
    def generate_markdown_report(self, filename: str = "风电场雷达探测影响分析报告.md"):
        """
        生成中文Markdown格式的分析报告
        
        Parameters:
        -----------
        filename : str
            报告文件名（中文）
        """
        if not self.results:
            print("没有可用的分析结果")
            return
        
        df = self.results_to_dataframe()
        summary = self.generate_summary_report()
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write("# 风电场雷达探测影响分析报告\n\n")
            
            f.write("## 执行摘要\n\n")
            f.write(f"- **分析时间**: {summary.get('analysis_time', '未知')}\n")
            f.write(f"- **风电场规模**: {summary.get('num_turbines', 0)} 个风机\n")
            f.write(f"- **分析目标数量**: {summary.get('num_targets', len(self.results))} 个\n")
            f.write(f"- **总仿真时间**: {summary.get('total_simulation_time', 0):.1f} 秒\n")
            f.write(f"- **平均每个目标仿真时间**: {summary.get('avg_simulation_time_per_target', 0):.1f} 秒\n\n")
            
            f.write("## 主要指标统计\n\n")
            f.write("| 指标 | 平均值 | 标准差 | 最小值 | 最大值 |\n")
            f.write("|------|--------|--------|--------|--------|\n")
            
            # 定义要显示的指标
            metrics_to_show = [
                ('功率下降dB', '功率下降 (dB)'),
                ('功率下降比', '功率下降比'),
                ('信干比下降dB', '信干比下降 (dB)'),
                ('检测概率下降', '检测概率下降'),
                ('综合影响率', '综合影响率')
            ]
            
            for col, name in metrics_to_show:
                if col in df.columns:
                    avg_val = df[col].mean()
                    std_val = df[col].std()
                    min_val = df[col].min()
                    max_val = df[col].max()
                    
                    if col in ['功率下降dB', '信干比下降dB']:
                        f.write(f"| {name} | {avg_val:.2f} | {std_val:.2f} | {min_val:.2f} | {max_val:.2f} |\n")
                    else:
                        f.write(f"| {name} | {avg_val:.3f} | {std_val:.3f} | {min_val:.3f} | {max_val:.3f} |\n")
            
            f.write("\n## 详细结果表\n\n")
            
            # 简化显示，只显示关键列和前10行
            key_columns = ['目标ID', '目标距离', '目标高度', '风机数量', 
                        '功率下降dB', '信干比下降dB', '综合影响率', '影响等级']
            
            display_columns = [col for col in key_columns if col in df.columns]
            display_df = df[display_columns].head(10)
            
            f.write(display_df.to_markdown(index=False))
            f.write("\n\n*注: 表格仅显示前10行，完整数据请查看CSV/Excel文件*\n\n")
            
            f.write("## 影响等级分布\n\n")
            if '影响等级' in df.columns:
                level_counts = df['影响等级'].value_counts()
                for level, count in level_counts.items():
                    percentage = count / len(df) * 100
                    f.write(f"- **{level}影响**: {count}个目标 ({percentage:.1f}%)\n")
            f.write("\n")
            
            f.write("## 关键发现\n\n")
            
            # 自动生成关键发现
            if not df.empty:
                # 找出受影响最严重的目标
                max_impact_idx = df['综合影响率'].idxmax()
                max_impact_target = df.loc[max_impact_idx]
                
                f.write(f"1. **最严重受影响目标**: 目标ID {int(max_impact_target['目标ID'])} "
                    f"(距离 {max_impact_target['目标距离']:.0f}米) "
                    f"综合影响率达到 {max_impact_target['综合影响率']:.3f}\n")
                
                # 计算平均影响
                avg_impact = df['综合影响率'].mean()
                if avg_impact < 0.1:
                    impact_level = "轻微"
                elif avg_impact < 0.3:
                    impact_level = "中等"
                elif avg_impact < 0.5:
                    impact_level = "显著"
                else:
                    impact_level = "严重"
                    
                f.write(f"2. **平均影响水平**: {impact_level}影响 (平均综合影响率: {avg_impact:.3f})\n")
                
                # 距离与影响的关系
                correlation = df['目标距离'].corr(df['综合影响率'])
                if correlation < -0.3:
                    distance_relation = "负相关（距离越近影响越大）"
                elif correlation > 0.3:
                    distance_relation = "正相关（距离越远影响越大）"
                else:
                    distance_relation = "相关性不明显"
                    
                f.write(f"3. **距离影响关系**: {distance_relation} (相关系数: {correlation:.3f})\n")
            
            f.write("\n## 建议措施\n\n")
            f.write("1. **信号处理优化**: 对风电场附近空域采用增强的信号处理算法\n")
            f.write("2. **检测门限调整**: 在距离风电场3公里内的区域提高检测门限\n")
            f.write("3. **杂波抑制**: 考虑使用自适应波束形成技术抑制风机杂波\n")
            f.write("4. **参数优化**: 优化雷达工作参数以减少多普勒模糊\n")
            f.write("5. **监测预警**: 建立风电场影响监测和预警机制\n\n")
            
            f.write("---\n\n")
            f.write(f"*报告生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}*  \n")
            f.write("*分析工具: 风电场雷达探测影响分析系统*\n")
        
        print(f"Markdown报告已保存: {filename}")

# 使用示例
if __name__ == "__main__":
    # 演示如何使用该模块
    print("风电场雷达探测影响分析模块")
    print("=" * 50)    

    # analyzer = WindFarmImpactAnalyzer(radar_system)
    
    print("\n模块功能:")
    print("1. 风电场创建和管理")
    print("2. 雷达仿真场景设置")
    print("3. 信号处理和指标计算")
    print("4. 结果分析和可视化")
    print("5. 多种格式结果输出")