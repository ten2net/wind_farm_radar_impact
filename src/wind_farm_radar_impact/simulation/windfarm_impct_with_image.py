"""
风电场雷达探测影响分析系统

该模块使用radarsimpy进行雷达仿真，分析风电场对雷达目标探测的影响，
提供完整的指标计算、可视化分析和报告生成功能。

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
import os
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Union
import warnings
from scipy.constants import speed_of_light
from scipy.signal import find_peaks, convolve
from scipy import signal
from scipy import linalg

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
    提供完整的指标计算、可视化分析和报告生成功能。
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
        self.radar_location = np.array(radar_location)
        self.radar_params = self._get_current_radar_params()
        self.turbines = []  # 风机列表
        self.results = []   # 分析结果列表
        self._simulation_cache = {}  # 仿真结果缓存
    
    def _get_current_radar_params(self) -> Dict:
        """获取当前雷达系统参数"""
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
                   tower_model: str = "data/wind_turbine_models/wind_turbine_tower.stl",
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
            
            # 风轮目标（旋转）
            rotor_target = {
                "model": turbine.rotor_model,
                "unit": "m",
                "location": turbine.rotor_location,
                "rotation": [0, -turbine.rotation_rate * timestamp, 0],
                "rotation_rate": (0, 0, 0)
            }
            
            turbine_targets.append(rotor_target)
        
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
        result = data["baseband"] + data["noise"]
        self._simulation_cache[cache_key] = result
        return result
    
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
        
        print(f"开始仿真，风机数量: {len(turbine_targets)}，目标位置: {point_target['location']}")
        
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
        samples_per_pulse = self.radar_params["samples_per_pulse"]
        pulses = self.radar_params["pulses"]
        
        range_window = signal.windows.hamming(samples_per_pulse, sym=True)
        dop_window = signal.windows.hamming(pulses, sym=True)        
        # 使用radarsimpy.processing进行距离-多普勒处理
        rd_map = range_doppler_fft(
            data,
            rwin=range_window,
            dwin=dop_window,
            rn=samples_per_pulse,
            dn=pulses
        )  
        
        # 计算目标距离门索引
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
    
    def linear_to_db(self, linear_value, reference=1.0):
        """
        将线性值转换为分贝值
        
        Parameters:
        -----------
        linear_value : float
            线性值
        reference : float
            参考值，默认为1.0
            
        Returns:
        --------
        db_value : float
            分贝值
        """
        if linear_value <= 0:
            return -np.inf
        return 10 * np.log10(linear_value / reference)
    
    def calculate_impact_metrics(self, scenario_data: Dict, target_location: Tuple[float, float, float],
                               turbine_ids: Optional[List[int]] = None) -> Dict:
        """
        计算风电场对目标探测的影响指标（使用分贝处理信号功率）
        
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
        
        # 将功率转换为分贝值
        target_power_no_turbine_db = self.linear_to_db(target_power_no_turbine)
        target_power_with_turbine_db = self.linear_to_db(target_power_with_turbine)
        turbine_clutter_power_db = self.linear_to_db(turbine_clutter_power)
        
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
                single_turbine_power_db = self.linear_to_db(single_turbine_power)
                
                turbine = self.turbines[turbine_id]
                individual_impacts[turbine_id] = {
                    'turbine_range': turbine.range_to_radar,
                    'individual_clutter_power': single_turbine_power,
                    'individual_clutter_power_db': single_turbine_power_db,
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
            
            # 信号强度指标（线性值）
            'target_power_no_turbine': target_power_no_turbine,
            'target_power_with_turbine': target_power_with_turbine,
            'total_clutter_power': turbine_clutter_power,
            
            # 信号强度指标（分贝值）
            'target_power_no_turbine_db': target_power_no_turbine_db,
            'target_power_with_turbine_db': target_power_with_turbine_db,
            'total_clutter_power_db': turbine_clutter_power_db,
            
            # 影响指标
            'power_reduction_db': power_reduction_db,
            'power_reduction_ratio': power_reduction_ratio,
            'sir_reduction_db': sir_reduction_db,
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
    
    def analyze_turbine_contributions(self, target_locations: List[Tuple[float, float, float]], 
                                    density: float = 0.2) -> pd.DataFrame:
        """
        分析每个风机对各个点目标的影响，并生成汇总表
        
        Parameters:
        -----------
        target_locations : list
            目标位置列表，每个位置为 (x, y, z)
        density : float
            仿真密度
            
        Returns:
        --------
        contribution_df : pandas.DataFrame
            风机对目标的影响分析表，包含每个风机的影响和全部风机的总影响
        """
        if not self.turbines:
            print("警告: 没有可用的风机数据")
            return pd.DataFrame()
        
        print("开始分析风机对目标的影响贡献...")
        print(f"风机数量: {len(self.turbines)}")
        print(f"目标数量: {len(target_locations)}")
        
        # 存储所有结果
        all_results = []
        
        # 分析每个风机对每个目标的影响
        for i, target_loc in enumerate(target_locations):
            target_range = np.linalg.norm(np.array(target_loc) - self.radar_location)
            target_height = target_loc[2]
            
            print(f"\n分析目标 {i+1}/{len(target_locations)}: {target_loc} (距离: {target_range:.0f}米)")
            
            # 创建点目标
            point_target = {
                'location': target_loc,
                'speed': (15, 0, 0),
                'rcs': 10,
                'phase': 0
            }
            
            # 1. 先分析只有目标的情况（基准）
            print("  仿真基准场景: 只有目标")
            baseline_data = self._simulate_scenario([point_target], "baseline_target", density)
            baseline_power, doppler_bin, _ = self.extract_signal_power(baseline_data, target_range) # type: ignore
            baseline_power_db = self.linear_to_db(baseline_power)
            
            target_results = {
                'target_id': i,
                'target_location': target_loc,
                'target_range': target_range,
                'target_height': target_height,
                'baseline_power': baseline_power,
                'baseline_power_db': baseline_power_db
            }
            
            # 2. 分析每个风机单独的影响
            turbine_contributions = {}
            
            for j, turbine in enumerate(self.turbines):
                print(f"  分析风机 {j+1}/{len(self.turbines)}: ID {turbine.id}")
                
                # 仿真只有这个风机和目标的情况
                turbine_targets = self._create_turbine_targets([turbine.id])
                combined_targets = turbine_targets + [point_target]
                
                scenario_key = f"turbine_{turbine.id}_target_{i}"
                combined_data = self._simulate_scenario(combined_targets, scenario_key, density)
                
                # 提取信号功率
                combined_power, _, _ = self.extract_signal_power(combined_data, target_range, doppler_bin) # type: ignore
                combined_power_db = self.linear_to_db(combined_power)
                
                # 计算这个风机的影响
                power_reduction = baseline_power - combined_power
                power_reduction_ratio = power_reduction / baseline_power if baseline_power > 0 else 1.0
                power_reduction_db = baseline_power_db - combined_power_db if combined_power_db > -np.inf else np.inf
                
                # 存储单个风机的影响
                turbine_contributions[turbine.id] = {
                    'turbine_id': turbine.id,
                    'turbine_range': turbine.range_to_radar,
                    'combined_power': combined_power,
                    'combined_power_db': combined_power_db,
                    'power_reduction': power_reduction,
                    'power_reduction_ratio': power_reduction_ratio,
                    'power_reduction_db': power_reduction_db
                }
            
            # 3. 分析全部风机的影响
            print("  分析全部风机的影响")
            all_turbine_targets = self._create_turbine_targets(list(range(len(self.turbines))))
            all_turbine_targets=all_turbine_targets[:2] #测试时只用两个，多了cuda内存不够
            all_combined_targets = all_turbine_targets + [point_target]
            
            all_combined_data = self._simulate_scenario(all_combined_targets, f"all_turbines_target_{i}", density)
            all_combined_power, _, _ = self.extract_signal_power(all_combined_data, target_range, doppler_bin) # type: ignore
            all_combined_power_db = self.linear_to_db(all_combined_power)
            
            # 计算全部风机的影响
            all_power_reduction = baseline_power - all_combined_power
            all_power_reduction_ratio = all_power_reduction / baseline_power if baseline_power > 0 else 1.0
            all_power_reduction_db = baseline_power_db - all_combined_power_db if all_combined_power_db > -np.inf else np.inf
            
            # 存储全部风机的影响
            turbine_contributions['all_turbines'] = {
                'turbine_id': 'all',
                'turbine_range': 'N/A',
                'combined_power': all_combined_power,
                'combined_power_db': all_combined_power_db,
                'power_reduction': all_power_reduction,
                'power_reduction_ratio': all_power_reduction_ratio,
                'power_reduction_db': all_power_reduction_db
            }
            
            target_results['turbine_contributions'] = turbine_contributions
            all_results.append(target_results)
            
            # 打印进度
            print(f"  完成目标 {i+1}/{len(target_locations)} - 全部风机影响: {all_power_reduction_db:.2f} dB")
        
        # 生成汇总数据框
        contribution_df = self._create_contribution_dataframe(all_results)
        
        return contribution_df
    
    def _create_contribution_dataframe(self, all_results: List[Dict]) -> pd.DataFrame:
        """创建风机对目标影响的汇总数据框"""
        rows = []
        
        for result in all_results:
            target_id = result['target_id']
            target_loc = result['target_location']
            target_range = result['target_range']
            baseline_power_db = result['baseline_power_db']
            
            turbine_contributions = result['turbine_contributions']
            
            # 为每个风机添加一行
            for turbine_key, contribution in turbine_contributions.items():
                # 计算贡献度（相对于全部风机的影响）
                if turbine_key != 'all_turbines':
                    # 单个风机的贡献度 = 单个风机的影响 / 全部风机的影响
                    if contribution['power_reduction_db'] < np.inf and turbine_contributions['all_turbines']['power_reduction_db'] > 0:
                        contribution_ratio = contribution['power_reduction_db'] / turbine_contributions['all_turbines']['power_reduction_db']
                    else:
                        contribution_ratio = 0
                else:
                    contribution_ratio = 1.0  # 全部风机的贡献度为1
                
                row = {
                    '目标ID': target_id,
                    '目标X坐标': target_loc[0],
                    '目标Y坐标': target_loc[1],
                    '目标Z坐标': target_loc[2],
                    '目标距离': target_range,
                    '目标高度': target_loc[2],
                    '基准信号功率_dB': baseline_power_db,
                    
                    '风机ID': contribution['turbine_id'],
                    '风机距离': contribution['turbine_range'] if contribution['turbine_range'] != 'N/A' else np.nan,
                    
                    '有风机信号功率_dB': contribution['combined_power_db'],
                    '功率下降_dB': contribution['power_reduction_db'],
                    '功率下降比': contribution['power_reduction_ratio'],
                    '贡献度比例': contribution_ratio,
                    
                    '影响等级': self._get_impact_level(contribution['power_reduction_db']),
                    '贡献等级': self._get_contribution_level(contribution_ratio)
                }
                
                rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # 对数值列保留3位小数
        numeric_columns = ['目标距离', '目标高度', '基准信号功率_dB', '风机距离', 
                          '有风机信号功率_dB', '功率下降_dB', '功率下降比', '贡献度比例']
        
        for col in numeric_columns:
            if col in df.columns:
                df[col] = df[col].round(3)
        
        return df
    
    def _get_impact_level(self, power_reduction_db: float) -> str:
        """根据功率下降值确定影响等级"""
        if power_reduction_db < 0.1:
            return "可忽略"
        elif power_reduction_db < 1:
            return "轻微"
        elif power_reduction_db < 3:
            return "中等"
        elif power_reduction_db < 6:
            return "显著"
        else:
            return "严重"
    
    def _get_contribution_level(self, contribution_ratio: float) -> str:
        """根据贡献度比例确定贡献等级"""
        if contribution_ratio < 0.01:
            return "微小"
        elif contribution_ratio < 0.05:
            return "较小"
        elif contribution_ratio < 0.1:
            return "中等"
        elif contribution_ratio < 0.2:
            return "较大"
        else:
            return "主要"
    
    def plot_range_doppler_map(self, data: np.ndarray, scenario_name: str, 
                              target_info: Dict, save_dir: str = "outputs/figures",
                              figsize: Tuple[int, int] = (12, 8), dpi: int = 150) -> Optional[str]:
        """
        绘制并保存距离-多普勒图
        
        Parameters:
        -----------
        data : np.ndarray
            雷达回波数据，形状为 [channels, pulses, adc_samples]
        scenario_name : str
            场景名称，用于文件名
        target_info : dict
            目标信息，包含位置、距离等
        save_dir : str
            图像保存目录
        figsize : tuple
            图像尺寸 (宽, 高)
        dpi : int
            图像分辨率
            
        Returns:
        --------
        filepath : str or None
            保存的图像文件路径
        """
        # 确保保存目录存在
        os.makedirs(save_dir, exist_ok=True)
        
        # 生成文件名
        target_range = target_info.get('target_range', 0)
        target_height = target_info.get('target_height', 0)
        filename = f"{scenario_name}_距离{target_range:.0f}m_高度{target_height:.0f}m.png"
        filepath = os.path.join(save_dir, filename)
        
        try:
            # 获取雷达参数
            samples_per_pulse = self.radar_params.get("samples_per_pulse", 256)
            pulses = self.radar_params.get("pulses", 64)
            prf = self.radar_params.get("prf", 1000)
            sampling_rate = self.radar_params.get("sampling_rate", 10e6)
            
            # 计算距离和多普勒参数
            max_range = (3e8 * samples_per_pulse) / (2 * sampling_rate)
            max_doppler = prf / 2
            
            # 生成距离-多普勒图
            rd_map = range_doppler_fft(
                data,
                rn=samples_per_pulse,
                dn=pulses
            )
            
            # 对多通道数据进行非相干积累
            if rd_map.ndim > 3:  # 多通道
                rd_power = np.sum(np.abs(rd_map)**2, axis=0)  # 积累所有通道
            else:  # 单通道
                rd_power = np.abs(rd_map[0])**2  # 取第一个通道
            
            # 转换为分贝尺度
            rd_db = 10 * np.log10(rd_power + 1e-10)  # 避免log(0)
            
            # 创建图像
            fig = plt.figure(figsize=figsize, dpi=dpi)
            gs = GridSpec(2, 2, figure=fig, width_ratios=[3, 1], height_ratios=[1, 3])
            
            # 1. 主距离-多普勒图
            ax1 = fig.add_subplot(gs[1, 0])
            extent = [0, max_range, -max_doppler, max_doppler]
            im = ax1.imshow(rd_db, aspect='auto', extent=extent,  # type: ignore
                            cmap='jet', origin='lower', vmin=np.percentile(rd_db, 5), 
                            vmax=np.percentile(rd_db, 95))
            ax1.set_xlabel('距离 (m)')
            ax1.set_ylabel('多普勒频率 (Hz)')
            ax1.set_title(f'{scenario_name} - 距离多普勒图')
            
            # 标记目标位置
            target_range_bin = int((2 * target_range * sampling_rate) / 3e8)
            if target_range_bin < samples_per_pulse:
                ax1.axvline(x=target_range, color='white', linestyle='--', alpha=0.7, 
                            label=f'目标距离: {target_range:.0f}m')
                ax1.legend()
            
            # 添加颜色条
            plt.colorbar(im, ax=ax1, label='功率 (dB)')
            
            # 2. 距离剖面（在目标多普勒门）
            ax2 = fig.add_subplot(gs[0, 0], sharex=ax1)
            doppler_profile = np.mean(rd_db, axis=0)  # 平均多普勒维
            ax2.plot(np.linspace(0, max_range, samples_per_pulse), doppler_profile, 'b-', linewidth=1)
            ax2.set_ylabel('功率 (dB)')
            ax2.set_title('距离剖面')
            ax2.grid(True, alpha=0.3)
            ax2.set_xlim(0, max_range)
            
            # 标记目标距离
            ax2.axvline(x=target_range, color='red', linestyle='--', alpha=0.7)
            ax2.text(target_range, np.max(doppler_profile)*0.9, 
                    f'目标: {target_range:.0f}m', ha='center', color='red')
            
            # 3. 多普勒剖面（在目标距离门）
            ax3 = fig.add_subplot(gs[1, 1], sharey=ax1)
            range_profile = np.mean(rd_db, axis=1)  # 平均距离维
            ax3.plot(range_profile, np.linspace(-max_doppler, max_doppler, pulses), 'r-', linewidth=1)
            ax3.set_xlabel('功率 (dB)')
            ax3.set_title('多普勒剖面')
            ax3.grid(True, alpha=0.3)
            ax3.set_ylim(-max_doppler, max_doppler)
            
            # 添加统计信息文本框
            stats_text = (f"目标距离: {target_range:.0f} m\n"
                         f"目标高度: {target_height:.0f} m\n"
                         f"最大功率: {np.max(rd_db):.1f} dB\n"
                         f"平均功率: {np.mean(rd_db):.1f} dB")
            
            ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes, 
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            plt.tight_layout()
            plt.savefig(filepath, dpi=dpi, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            plt.close()
            
            print(f"距离-多普勒图已保存: {filepath}")
            return filepath
            
        except Exception as e:
            print(f"生成距离-多普勒图时出错: {e}")
            return None
    
    def simulate_scenarios_with_plots(self, point_target: Dict, 
                                    turbine_ids: Optional[List[int]] = None,
                                    density: float = 0.2,
                                    save_plots: bool = True,
                                    plot_dir: str = "outputs/figures") -> Dict[str, np.ndarray]:
        """
        仿真三种场景并绘制距离-多普勒图
        
        Parameters:
        -----------
        point_target : dict
            点目标参数
        turbine_ids : list or None
            指定的风机ID列表
        density : float
            仿真密度
        save_plots : bool
            是否保存距离-多普勒图
        plot_dir : str
            图像保存目录
            
        Returns:
        --------
        scenario_data : dict
            包含三种场景仿真数据和图像路径的字典
        """
        # 获取时间戳
        timestamp = self.radar_system.time_prop.get("timestamp", 0.0)
        
        # 创建目标列表
        turbine_targets = self._create_turbine_targets(turbine_ids, timestamp)
        turbine_targets=turbine_targets[:2] #测试时只用两个，多了cuda内存不够
        
        target_location = point_target['location']
        target_range = np.linalg.norm(np.array(target_location) - self.radar_location)
        target_height = target_location[2]
        
        target_info = {
            'target_location': target_location,
            'target_range': target_range,
            'target_height': target_height
        }
        
        print(f"开始仿真，风机数量: {len(turbine_targets)}，目标位置: {target_location}")
        
        scenario_data = {}
        simulation_times = {}
        plot_paths = {}
        
        # 场景1: 只有目标
        print("仿真场景1: 只有目标")
        tic = time.time()
        scenario_data['target_only'] = self._simulate_scenario(
            [point_target], "target_only", density
        )
        simulation_times['target_only'] = time.time() - tic
        
        # 绘制距离-多普勒图
        if save_plots:
            plot_path = self.plot_range_doppler_map(
                scenario_data['target_only'], 
                "只有目标", 
                target_info, 
                plot_dir
            )
            plot_paths['target_only'] = plot_path
        
        # 场景2: 只有风机
        print("仿真场景2: 只有风机")
        tic = time.time()
        scenario_data['turbine_only'] = self._simulate_scenario(
            turbine_targets, "turbine_only", density
        )
        simulation_times['turbine_only'] = time.time() - tic
        
        # 绘制距离-多普勒图
        if save_plots:
            plot_path = self.plot_range_doppler_map(
                scenario_data['turbine_only'], 
                "只有风机", 
                target_info, 
                plot_dir
            )
            plot_paths['turbine_only'] = plot_path
        
        # 场景3: 目标+风机
        print("仿真场景3: 目标+风机")
        tic = time.time()
        combined_targets = turbine_targets + [point_target]
        scenario_data['combined'] = self._simulate_scenario(
            combined_targets, "combined", density
        )
        simulation_times['combined'] = time.time() - tic
        
        # 绘制距离-多普勒图
        if save_plots:
            plot_path = self.plot_range_doppler_map(
                scenario_data['combined'], 
                "目标加风机", 
                target_info, 
                plot_dir
            )
            plot_paths['combined'] = plot_path
        
        scenario_data['simulation_times'] = simulation_times
        scenario_data['plot_paths'] = plot_paths
        scenario_data['target_info'] = target_info
        
        return scenario_data
    
    def analyze_impact_with_plots(self, target_location: Tuple[float, float, float],
                               turbine_ids: Optional[List[int]] = None,
                               density: float = 0.2,
                               save_plots: bool = True,
                               plot_dir: str = "outputs/figures") -> Dict:
        """
        分析风电场对指定目标的影响，并生成距离-多普勒图
        
        Parameters:
        -----------
        target_location : tuple
            目标位置 (x, y, z)
        turbine_ids : list or None
            指定的风机ID列表
        density : float
            仿真密度
        save_plots : bool
            是否保存距离-多普勒图
        plot_dir : str
            图像保存目录
            
        Returns:
        --------
        result : dict
            包含影响指标和图像路径的结果字典
        """
        print(f"分析风电场对目标 {target_location} 的影响（包含距离-多普勒图）")
        
        # 创建点目标
        point_target = {
            'location': target_location,
            'speed': (15, 0, 0),
            'rcs': 10,
            'phase': 0
        }
        
        # 仿真三种场景并绘制图像
        scenario_data = self.simulate_scenarios_with_plots(
            point_target, turbine_ids, density, save_plots, plot_dir
        )
        
        # 计算影响指标
        metrics = self.calculate_impact_metrics(scenario_data, target_location, turbine_ids)
        
        # 保存结果
        result_entry = {
            'target_location': target_location,
            'turbine_ids': turbine_ids,
            'metrics': metrics,
            'scenario_data': scenario_data,  # 包含图像路径
            'timestamp': time.time()
        }
        
        self.results.append(result_entry)
        
        # 打印图像保存信息
        if save_plots and 'plot_paths' in scenario_data:
            print("\n距离-多普勒图已保存:")
            for scenario, path in scenario_data['plot_paths'].items(): # type: ignore
                if path:
                    print(f"  {scenario}: {path}")
        
        return result_entry
    
    def analyze_multiple_targets_with_plots(self, target_locations: List[Tuple[float, float, float]],
                                         turbine_ids: Optional[List[int]] = None,
                                         density: float = 0.2,
                                         save_plots: bool = True,
                                         plot_dir: str = "outputs/figures") -> List[Dict]:
        """
        分析风电场对多个目标的影响，并为每个目标生成距离-多普勒图
        
        Parameters:
        -----------
        target_locations : list
            目标位置列表
        turbine_ids : list or None
            指定的风机ID列表
        density : float
            仿真密度
        save_plots : bool
            是否保存距离-多普勒图
        plot_dir : str
            图像保存目录
            
        Returns:
        --------
        all_results : list
            所有目标的分析结果列表
        """
        all_results = []
        
        for i, target_loc in enumerate(target_locations):
            print(f"\n分析目标 {i+1}/{len(target_locations)}: {target_loc}")
            
            result = self.analyze_impact_with_plots(
                target_loc, turbine_ids, density, save_plots, plot_dir
            )
            result['target_id'] = i
            
            all_results.append(result)
            
            # 打印进度
            metrics = result['metrics']
            print(f"完成目标 {i+1}/{len(target_locations)} - 综合影响率: {metrics['comprehensive_impact']:.3f}")
        
        return all_results
    
    def generate_comparison_plot(self, target_location: Tuple[float, float, float],
                               scenario_data: Dict, save_path: Optional[str] = None,
                               figsize: Tuple[int, int] = (15, 10), dpi: int = 150):
        """
        生成三种场景的距离-多普勒图对比
        
        Parameters:
        -----------
        target_location : tuple
            目标位置
        scenario_data : dict
            包含三种场景数据的字典
        save_path : str or None
            图像保存路径，None则不保存
        figsize : tuple
            图像尺寸
        dpi : int
            图像分辨率
        """
        if not scenario_data or 'target_only' not in scenario_data:
            print("错误: 缺少必要的场景数据")
            return None
        
        # 确保保存目录存在
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        target_range = np.linalg.norm(np.array(target_location) - self.radar_location)
        target_height = target_location[2]
        
        # 获取雷达参数
        samples_per_pulse = self.radar_params.get("samples_per_pulse", 256)
        pulses = self.radar_params.get("pulses", 64)
        prf = self.radar_params.get("prf", 1000)
        sampling_rate = self.radar_params.get("sampling_rate", 10e6)
        
        # 计算距离和多普勒参数
        max_range = (3e8 * samples_per_pulse) / (2 * sampling_rate)
        max_doppler = prf / 2
        
        # 创建对比图
        fig = plt.figure(figsize=figsize, dpi=dpi)
        gs = GridSpec(2, 3, figure=fig)
        
        scenarios = [
            ('target_only', '只有目标'),
            ('turbine_only', '只有风机'), 
            ('combined', '目标+风机')
        ]
        
        # 计算统一的颜色范围
        all_data = []
        for scenario_key, _ in scenarios:
            if scenario_key in scenario_data:
                rd_map = range_doppler_fft(
                    scenario_data[scenario_key],
                    rn=samples_per_pulse,
                    dn=pulses
                )
                
                if rd_map.ndim > 3:
                    rd_power = np.sum(np.abs(rd_map)**2, axis=0)
                else:
                    rd_power = np.abs(rd_map[0])**2
                    
                rd_db = 10 * np.log10(rd_power + 1e-10)
                all_data.append(rd_db)
        
        if all_data:
            vmin = np.percentile(np.concatenate([d.flatten() for d in all_data]), 5)
            vmax = np.percentile(np.concatenate([d.flatten() for d in all_data]), 95)
        else:
            vmin, vmax = -100, 0
        
        # 绘制每个场景
        for i, (scenario_key, scenario_name) in enumerate(scenarios):
            if scenario_key not in scenario_data:
                continue
                
            # 生成距离-多普勒图
            rd_map = range_doppler_fft(
                scenario_data[scenario_key],
                rn=samples_per_pulse,
                dn=pulses
            )
            
            if rd_map.ndim > 3:
                rd_power = np.sum(np.abs(rd_map)**2, axis=0)
            else:
                rd_power = np.abs(rd_map[0])**2
                
            rd_db = 10 * np.log10(rd_power + 1e-10)
            
            # 主图
            ax = fig.add_subplot(gs[0, i])
            extent = [0, max_range, -max_doppler, max_doppler]
            im = ax.imshow(rd_db, aspect='auto', extent=extent,  # type: ignore
                          cmap='jet', origin='lower', vmin=vmin, vmax=vmax) # type: ignore
            ax.set_xlabel('距离 (m)')
            ax.set_ylabel('多普勒频率 (Hz)')
            ax.set_title(scenario_name)
            
            # 标记目标位置
            if scenario_key != 'turbine_only':  # 只有风机的场景没有目标
                ax.axvline(x=target_range, color='white', linestyle='--', alpha=0.7) # type: ignore
            
            # 距离剖面
            ax_profile = fig.add_subplot(gs[1, i])
            range_profile = np.mean(rd_db, axis=0)
            ax_profile.plot(np.linspace(0, max_range, samples_per_pulse), range_profile, 'b-')
            ax_profile.set_xlabel('距离 (m)')
            ax_profile.set_ylabel('功率 (dB)')
            ax_profile.grid(True, alpha=0.3)
            ax_profile.set_xlim(0, max_range)
            
            if scenario_key != 'turbine_only':
                ax_profile.axvline(x=target_range, color='red', linestyle='--', alpha=0.7) # type: ignore
                ax_profile.text(target_range, np.max(range_profile)*0.9,  # type: ignore
                              f'目标', ha='center', color='red')
        
        plt.tight_layout()
        
        # 添加总标题
        fig.suptitle(f'距离-多普勒图对比 (目标距离: {target_range:.0f}m, 高度: {target_height:.0f}m)', 
                     fontsize=16, y=0.95)
        
        if save_path:
            plt.savefig(save_path, dpi=dpi, bbox_inches='tight', 
                       facecolor='white', edgecolor='none')
            print(f"对比图已保存: {save_path}")
        
        plt.show()
        
        return fig
    
    def results_to_dataframe(self) -> pd.DataFrame:
        """
        将结果转换为pandas DataFrame（中文列名，数值列保留3位小数）
        
        Returns:
        --------
        df : pandas.DataFrame
            结果数据框（中文列名，数值列保留3位小数）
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
                
                # 信号强度指标（分贝值）
                '无风机信号功率_dB': metrics.get('target_power_no_turbine_db', -np.inf),
                '有风机信号功率_dB': metrics.get('target_power_with_turbine_db', -np.inf),
                '杂波功率_dB': metrics.get('total_clutter_power_db', -np.inf),
                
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
            '目标X坐标', '目标Y坐标', '目标Z坐标', '目标距离', '目标高度',
            '无风机信号功率', '有风机信号功率', '杂波功率',
            '无风机信号功率_dB', '有风机信号功率_dB', '杂波功率_dB',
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
            df.to_csv(csv_filename, index=False, encoding='utf-8-sig')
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
                                '单个风机杂波功率_dB': impact.get('individual_clutter_power_db', -np.inf),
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
                    return {k: convert_to_serializable(v) for k, v in obj.items() if k != 'scenario_data'}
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
        绘制分析结果图表（中文标签）
        
        Parameters:
        -----------
        save_path : str or None
            图表保存路径，None则不保存
        """
        if not self.results:
            print("没有可用的分析结果")
            return
        
        df = self.results_to_dataframe()
        
        fig = plt.figure(figsize=(16, 12))
        gs = GridSpec(3, 2, figure=fig)
        
        # 1. 综合影响率与目标距离的关系
        ax1 = fig.add_subplot(gs[0, 0])
        scatter = ax1.scatter(df['目标距离'], df['综合影响率'], 
                            c=df['综合影响率'], cmap='viridis', alpha=0.7, s=60)
        ax1.set_xlabel('目标距离 (米)')
        ax1.set_ylabel('综合影响率')
        ax1.set_title('目标距离 vs 综合影响率')
        ax1.grid(True, alpha=0.3)
        plt.colorbar(scatter, ax=ax1, label='综合影响率')
        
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
    
# 继续输出剩余代码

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
                    # 过滤掉无穷大值
                    valid_values = df[col][df[col] > -np.inf]
                    if len(valid_values) > 0:
                        avg_val = valid_values.mean()
                        std_val = valid_values.std()
                        min_val = valid_values.min()
                        max_val = valid_values.max()
                        
                        if col in ['功率下降dB', '信干比下降dB']:
                            f.write(f"| {name} | {avg_val:.2f} | {std_val:.2f} | {min_val:.2f} | {max_val:.2f} |\n")
                        else:
                            f.write(f"| {name} | {avg_val:.3f} | {std_val:.3f} | {min_val:.3f} | {max_val:.3f} |\n")
                    else:
                        f.write(f"| {name} | 无效 | 无效 | 无效 | 无效 |\n")
            
            f.write("\n## 详细结果表\n\n")
            
            # 简化显示，只显示关键列和前10行
            key_columns = ['目标ID', '目标距离', '目标高度', '风机数量', 
                          '功率下降dB', '信干比下降dB', '综合影响率', '影响等级']
            
            display_columns = [col for col in key_columns if col in df.columns]
            display_df = df[display_columns].head(10)
            
            # 确保显示时保留3位小数
            for col in display_df.select_dtypes(include=[np.number]).columns:
                display_df[col] = display_df[col].apply(lambda x: f"{x:.3f}" if not np.isinf(x) else "-∞")
            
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
                
                f.write(f"1. **最严重受影响目标**: 目标ID {int(max_impact_target['目标ID'])} " # type: ignore
                       f"(距离 {max_impact_target['目标距离']:.3f}米) "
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
                
                # 功率下降统计
                valid_power_reduction = df['功率下降dB'][df['功率下降dB'] > -np.inf]
                if len(valid_power_reduction) > 0:
                    avg_power_reduction = valid_power_reduction.mean()
                    f.write(f"3. **平均功率下降**: {avg_power_reduction:.3f} dB\n")
                
                # 信干比下降统计
                valid_sir_reduction = df['信干比下降dB'][df['信干比下降dB'] > -np.inf]
                if len(valid_sir_reduction) > 0:
                    avg_sir_reduction = valid_sir_reduction.mean()
                    f.write(f"4. **平均信干比下降**: {avg_sir_reduction:.3f} dB\n")
                
                # 信号功率统计
                valid_signal_power = df['无风机信号功率_dB'][df['无风机信号功率_dB'] > -np.inf]
                if len(valid_signal_power) > 0:
                    avg_signal_power = valid_signal_power.mean()
                    f.write(f"5. **平均无风机信号功率**: {avg_signal_power:.3f} dB\n")
            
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

    def generate_comprehensive_report(self, target_locations: List[Tuple[float, float, float]],
                                    filename_prefix: str = "风电场影响综合分析",
                                    density: float = 0.2,
                                    save_plots: bool = True,
                                    plot_dir: str = "outputs/figures") -> Dict:
        """
        生成综合分析报告，包含所有功能
        
        Parameters:
        -----------
        target_locations : list
            目标位置列表
        filename_prefix : str
            文件名前缀
        density : float
            仿真密度
        save_plots : bool
            是否保存距离-多普勒图
        plot_dir : str
            图像保存目录
            
        Returns:
        --------
        report : dict
            包含所有分析结果的字典
        """
        print("开始生成综合分析报告...")
        print("=" * 50)
        
        # 确保输出目录存在
        os.makedirs(plot_dir, exist_ok=True)
        
        # 1. 分析风电场对多个目标的影响
        print("1. 分析风电场对目标的影响...")
        all_results = self.analyze_multiple_targets_with_plots(
            target_locations=target_locations,
            density=density,
            save_plots=save_plots,
            plot_dir=plot_dir
        )
        
        # 2. 分析风机贡献度
        print("\n2. 分析风机对目标的贡献度...")
        contribution_df = self.analyze_turbine_contributions(
            target_locations=target_locations,
            density=density
        )
        
        # 3. 保存结果
        print("\n3. 保存分析结果...")
        self.save_results(filename_prefix)
        
        # 4. 生成对比图
        print("4. 生成对比图...")
        if all_results:
            # 为每个目标生成对比图
            for i, result in enumerate(all_results):
                target_loc = result['target_location']
                scenario_data = result.get('scenario_data', {})
                
                if scenario_data:
                    comparison_path = os.path.join(plot_dir, f"对比图_目标{i+1}.png")
                    self.generate_comparison_plot(
                        target_location=target_loc,
                        scenario_data=scenario_data,
                        save_path=comparison_path
                    )
        
        # 5. 生成Markdown报告
        print("5. 生成Markdown报告...")
        md_filename = f"{filename_prefix}.md"
        self.generate_markdown_report(md_filename)
        
        # 6. 生成摘要报告
        print("6. 生成摘要报告...")
        summary = self.generate_summary_report()
        
        # 7. 绘制综合图表
        print("7. 绘制综合图表...")
        chart_path = f"{filename_prefix}_综合图表.png"
        self.plot_results(chart_path)
        
        # 构建完整的报告字典
        report = {
            'analysis_time': time.strftime("%Y-%m-%d %H:%M:%S"),
            'target_locations': target_locations,
            'num_turbines': len(self.turbines),
            'num_targets': len(target_locations),
            'all_results': all_results,
            'contribution_analysis': contribution_df,
            'summary': summary,
            'files': {
                'csv_file': f"{filename_prefix}.csv",
                'excel_file': f"{filename_prefix}.xlsx",
                'json_file': f"{filename_prefix}_detai_result.json",
                'markdown_report': md_filename,
                'summary_chart': chart_path,
                'plot_directory': plot_dir
            }
        }
        
        # 保存报告配置
        config_file = f"{filename_prefix}_config.json"
        with open(config_file, 'w', encoding='utf-8') as f:
            # 转换numpy类型为Python原生类型
            def convert_to_serializable(obj):
                if isinstance(obj, (np.integer, np.floating)):
                    return obj.item()
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, pd.DataFrame):
                    obj.to_csv(f"{filename_prefix}_detail_result.csv", index=False, encoding='utf-8-sig')
                    return obj.to_dict(orient='records')                
                elif isinstance(obj, dict):
                    return {k: convert_to_serializable(v) for k, v in obj.items() if k != 'scenario_data'}
                elif isinstance(obj, list):
                    return [convert_to_serializable(item) for item in obj]
                else:
                    return obj
            print(f"report: {report}")
            serializable_report = convert_to_serializable(report)
            json.dump(serializable_report, f, indent=2, ensure_ascii=False)
        
        print(f"\n综合分析报告生成完成!")
        print("=" * 50)
        print(f"分析时间: {report['analysis_time']}")
        print(f"风电场规模: {report['num_turbines']} 个风机")
        print(f"分析目标数量: {report['num_targets']} 个")
        print(f"总仿真时间: {report['summary'].get('total_simulation_time', 0):.1f} 秒")
        print(f"平均影响率: {report['summary'].get('avg_comprehensive_impact', 0):.3f}")
        print(f"\n生成的文件:")
        for file_type, file_path in report['files'].items():
            print(f"  {file_type}: {file_path}")
        
        return report

# 使用示例
if __name__ == "__main__":
    # 演示如何使用完整的分析系统
    
    print("风电场雷达探测影响分析系统")
    print("=" * 50)
    
    # 注意: 实际使用时需要先定义radar_system对象
    # analyzer = WindFarmImpactAnalyzer(radar_system)
    
    # 创建示例风电场
    # analyzer.create_wind_farm_grid(
    #     center_location=(5000, 0, 100),
    #     rows=3, cols=4, spacing=300
    # )
    
    # 定义分析目标
    target_locations = [
        (800, 0, 100),    # 近距目标
        (2000, 0, 100),   # 中距目标  
        (4000, 0, 100),   # 风电场前方
        (6000, 0, 100),   # 风电场后方
        (5000, 500, 100), # 侧向目标
    ]
    
    # 生成综合分析报告
    # report = analyzer.generate_comprehensive_report(
    #     target_locations=target_locations,
    #     filename_prefix="风电场影响综合分析报告",
    #     density=0.2,
    #     save_plots=True,
    #     plot_dir="outputs/figures"
    # )
    
    print("\n系统功能演示完成!")
    print("实际使用时请取消注释代码并配置正确的radar_system对象")