import numpy as np
import radarsimpy
from radarsimpy import Radar, Transmitter, Receiver
from radarsimpy.simulator import sim_radar
from typing import Dict, List, Any, Tuple
import time

class WindFarmRadarSimulator:
    """风电场雷达仿真器"""
    
    def __init__(self, radar_config: Dict[str, Any], wind_farm_manager, target_manager):
        self.radar_config = radar_config
        self.wind_farm_manager = wind_farm_manager
        self.target_manager = target_manager
        self.radar_system = self._create_radar_system()
    
    def _create_radar_system(self) -> Radar:
        """创建雷达系统"""
        radar_params = self.radar_config['parameters']
        print(radar_params)
        # 创建发射器
        transmitter = Transmitter(
            f=9.4e9 ,#radar_params['frequency'],
            t=50e-6, #radar_params['pulse_width'],
            tx_power=10 * np.log10(radar_params['peak_power'] / 1e-3),  # 转换为dBm
            pulses=128,
            prp=1.0 / radar_params['prf'],
            channels=[dict(location=(0, 0, 0))]
        )
        
        # 创建接收器
        receiver = Receiver(
            fs=2.0 / 50e-6, # radar_params['pulse_width'],  # 采样率
            noise_figure=4.0,
            rf_gain=20.0,
            baseband_gain=50.0,
            load_resistor=1000,
            channels=[dict(location=(0, 0, 0))]
        )
        
        return Radar(transmitter=transmitter, receiver=receiver)
    
    def simulate_scenario(self, scenario_id: str, duration: float, time_step: float = 1.0) -> Dict[str, Any]:
        """仿真指定场景"""
        print(f"开始仿真场景: {scenario_id}")
        # scenario_config = self._get_scenario_config(scenario_id)
        
        # 初始化结果存储
        simulation_results = {
            'scenario_id': scenario_id,
            'timesteps': [],
            'detection_results': [],
            'clutter_characteristics': [],
            'performance_metrics': []
        }
        
        # 时间步进仿真
        current_time = 0
        while current_time <= duration:
            print(f"仿真时间: {current_time:.1f}s / {duration:.1f}s")
            
            # 更新目标位置
            self.target_manager.update_target_positions(time_step)
            
            # 获取当前时刻目标状态
            targets_state = self.target_manager.get_targets_at_time(current_time)
            
            # 执行雷达仿真
            timestep_result = self._simulate_timestep(current_time, targets_state)
            simulation_results['timesteps'].append(timestep_result)
            
            current_time += time_step
        
        # 后处理：计算性能指标
        simulation_results['performance_metrics'] = self._calculate_performance_metrics(
            simulation_results['timesteps']
        )
        
        return simulation_results
    
    def _simulate_timestep(self, timeit: float, targets_state: Dict[str, Any]) -> Dict[str, Any]:
        """仿真单个时间步"""
        # 创建仿真目标（风机 + 真实目标）
        simulation_targets = self._create_simulation_targets(targets_state)
        simulation_targets = simulation_targets[:2]
        
        # 执行雷达仿真
        tic = time.time()
        data = sim_radar(
            radar=self.radar_system,
            targets=simulation_targets,
            density=0.1,  # 降低密度以提高性能
            level='sample'
        )
        toc = time.time()
        
        # 处理仿真结果
        baseband = data['baseband']
        timestamp = data['timestamp']
        
        # 信号处理：距离多普勒分析
        range_doppler_result = self._process_range_doppler(baseband)
        
        # 目标检测
        detection_result = self._perform_target_detection(range_doppler_result, targets_state)
        
        return {
            'time': timeit,
            'simulation_time': toc - tic,
            'baseband_data': baseband,
            'range_doppler_map': range_doppler_result,
            'detections': detection_result,
            'clutter_power': self._calculate_clutter_power(range_doppler_result)
        }
    
    def _create_simulation_targets(self, targets_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """创建仿真目标列表"""
        simulation_targets = []
        
        # 添加风机目标
        turbines = self.wind_farm_manager.turbines
        for turbine in turbines:
            # 计算风机在雷达坐标系中的位置
            turbine_location = turbine['location_enu']
            
            # 创建风机目标模型
            turbine_target = {
                'model': turbine['model_path'],
                'location': turbine_location,
                'speed': (0, 0, 0),  # 假设风机位置固定
                'rcs': turbine['rcs_model'],
                'rotation': [0, turbine['rotation_speed_rads'], 0],  # 绕y轴旋转
                'name': f"turbine_{turbine['id']}"
            }
            simulation_targets.append(turbine_target)
        
        # 添加真实目标
        for target_type in ['airborne', 'surface']:
            for target in targets_state[target_type]:
                target_location = target['current_position']
                
                real_target = {
                    'location': target_location,
                    'speed': target['velocity'],
                    'rcs': target['rcs'],
                    'name': f"{target_type}_{target['id']}"
                }
                simulation_targets.append(real_target)
        
        return simulation_targets
    
    def _process_range_doppler(self, baseband_data: np.ndarray) -> Dict[str, Any]:
        """距离多普勒处理"""
        # 简化实现：实际应用中需要完整的信号处理链
        num_pulses, num_samples = baseband_data.shape[1], baseband_data.shape[2]
        
        # 距离FFT
        range_fft = np.fft.fft(baseband_data[0], axis=1)
        
        # 多普勒FFT
        doppler_fft = np.fft.fft(range_fft, axis=0)
        
        # 计算功率谱
        power_spectrum = 20 * np.log10(np.abs(doppler_fft) + 1e-10)
        
        return {
            'range_doppler_map': power_spectrum,
            'range_bins': np.arange(num_samples),
            'doppler_bins': np.arange(num_pulses)
        }
    
    def _perform_target_detection(self, range_doppler_result: Dict[str, Any], 
                                targets_state: Dict[str, Any]) -> Dict[str, Any]:
        """执行目标检测"""
        # 简化CFAR检测实现
        rd_map = range_doppler_result['range_doppler_map']
        
        # 自适应阈值检测
        detection_threshold = np.median(rd_map) + 10  # 简化的阈值
        
        detections = np.where(rd_map > detection_threshold)
        
        # 关联检测与真实目标
        target_detections = self._associate_detections(detections, targets_state)
        
        return {
            'raw_detections': detections,
            'associated_detections': target_detections,
            'detection_threshold': detection_threshold
        }
    
    def _associate_detections(self, detections: Tuple, targets_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """关联检测与真实目标"""
        # 简化实现：实际需要更复杂的数据关联算法
        associated_detections = []
        
        # 这里实现检测与目标的关联逻辑
        # ...
        
        return associated_detections
    
    def _calculate_clutter_power(self, range_doppler_result: Dict[str, Any]) -> float:
        """计算杂波功率"""
        rd_map = range_doppler_result['range_doppler_map']
        return float(np.median(rd_map))
    
    def _calculate_performance_metrics(self, timestep_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算性能指标"""
        # 统计检测性能
        total_detections = 0
        true_detections = 0
        false_detections = 0
        
        for result in timestep_results:
            detections = result['detections']['associated_detections']
            total_detections += len(detections)
            # 这里需要实现真假检测的统计
        
        # 计算检测概率和虚警率（简化）
        pd = true_detections / max(total_detections, 1)
        far = false_detections / max(total_detections, 1)
        
        return {
            'probability_of_detection': pd,
            'false_alarm_rate': far,
            'total_detections': total_detections
        }
