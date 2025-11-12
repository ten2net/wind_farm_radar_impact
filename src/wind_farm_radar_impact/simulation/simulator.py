import numpy as np
import time
from typing import Dict, List, Any, Tuple
from radarsimpy.simulator import sim_radar

from ..processing import SignalProcessingPipeline, SignalProcessingConfig
from ..analysis import PerformanceAnalyzer, ClutterAnalyzer, DetectionAnalyzer
from .radar_system import RadarSystemBuilder

class WindFarmRadarSimulator:
    """风电场雷达仿真器基类"""
    
    def __init__(self, radar_config: Dict[str, Any], wind_farm_manager, target_manager):
        self.radar_config = radar_config
        self.wind_farm_manager = wind_farm_manager
        self.target_manager = target_manager
        
        # 构建雷达系统
        self.radar_builder = RadarSystemBuilder(radar_config)
        self.radar_builder.validate_config()
        self.radar_system = self.radar_builder.build_radar_system()
        
        # 初始化结果存储
        self.simulation_results = []
    
    def simulate_scenario(self, scenario_id: str, duration: float, time_step: float = 1.0) -> Dict[str, Any]:
        """仿真指定场景"""
        print(f"开始仿真场景: {scenario_id}")
        
        simulation_results = {
            'scenario_id': scenario_id,
            'timesteps': [],
            'performance_metrics': {}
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
        
        self.simulation_results.append(simulation_results)
        return simulation_results
    
    def _simulate_timestep(self, timeit: float, targets_state: Dict[str, Any]) -> Dict[str, Any]:
        """仿真单个时间步"""
        # 创建仿真目标
        simulation_targets = self._create_simulation_targets(targets_state)
        simulation_targets = simulation_targets[:2]  # 限制目标数量
        
        # 执行雷达仿真
        tic = time.time()
        data = sim_radar(
            radar=self.radar_system,
            targets=simulation_targets,
            density=0.1,
            level='sample'
        )
        toc = time.time()
        
        return {
            'time': timeit,
            'simulation_time': toc - tic,
            'baseband_data': data['baseband'],
            'timestamp': data['timestamp'],
            'targets_state': targets_state
        }
    
    def _create_simulation_targets(self, targets_state: Dict[str, Any]) -> List[Dict[str, Any]]:
        """创建仿真目标列表"""
        simulation_targets = []
        
        # 添加风机目标
        turbines = self.wind_farm_manager.turbines
        for turbine in turbines:
            turbine_location = turbine['location_enu']
            turbine_target = {
                'model': turbine['model_path'],
                'location': turbine_location,
                'speed': (0, 0, 0),
                'rcs': turbine['rcs_model'],
                'rotation': [0, turbine['rotation_speed_rads'], 0],
                'name': f"turbine_{turbine['id']}"
            }
            simulation_targets.append(turbine_target)
        
        # 添加真实目标
        for target_type in ['airborne', 'surface']:
            for target in targets_state.get(target_type, []):
                target_location = target['current_position']
                real_target = {
                    'location': target_location,
                    'speed': target['velocity'],
                    'rcs': target['rcs'],
                    'name': f"{target_type}_{target['id']}"
                }
                simulation_targets.append(real_target)
        
        return simulation_targets
    
    def get_simulation_results(self) -> List[Dict[str, Any]]:
        """获取仿真结果"""
        return self.simulation_results

class EnhancedWindFarmRadarSimulator(WindFarmRadarSimulator):
    """增强的风电场雷达仿真器"""
    
    def __init__(self, radar_config: Dict[str, Any], wind_farm_manager, target_manager,
                 signal_processing_config=None):
        super().__init__(radar_config, wind_farm_manager, target_manager)
        
        # 信号处理配置
        if signal_processing_config is None:
            signal_processing_config = SignalProcessingConfig()
        
        self.signal_processing_config = signal_processing_config
        self.signal_pipeline = SignalProcessingPipeline(signal_processing_config)
        
        # 分析器
        self.performance_analyzer = PerformanceAnalyzer()
        self.clutter_analyzer = ClutterAnalyzer()
        self.detection_analyzer = DetectionAnalyzer()
        
        # 结果存储
        self.signal_processing_results = []
    
    def _simulate_timestep(self, timeit: float, targets_state: Dict[str, Any]) -> Dict[str, Any]:
        """增强的时间步仿真"""
        # 执行基类仿真
        base_result = super()._simulate_timestep(timeit, targets_state)
        
        # 信号处理
        signal_processing_result = self.signal_pipeline.process(
            base_result['baseband_data'], 
            self.radar_system
        )
        
        # 目标检测
        detection_result = self.detection_analyzer.perform_detection(
            signal_processing_result, 
            targets_state
        )
        
        # 杂波分析
        clutter_analysis = self.clutter_analyzer.analyze(signal_processing_result)
        
        # 合并结果
        enhanced_result = {
            **base_result,
            'signal_processing': signal_processing_result,
            'detections': detection_result,
            'clutter_analysis': clutter_analysis
        }
        
        self.signal_processing_results.append(enhanced_result)
        return enhanced_result
    
    def simulate_scenario(self, scenario_id: str, duration: float, time_step: float = 1.0) -> Dict[str, Any]:
        """增强的场景仿真"""
        simulation_results = super().simulate_scenario(scenario_id, duration, time_step)
        
        # 性能分析
        performance_metrics = self.performance_analyzer.analyze_simulation(
            self.signal_processing_results
        )
        simulation_results['performance_metrics'] = performance_metrics
        
        return simulation_results
    
    def set_processing_level(self, level):
        """动态设置信号处理级别"""
        self.signal_processing_config.level = level
        self.signal_pipeline = SignalProcessingPipeline(self.signal_processing_config)
    
    def get_processing_results(self) -> List[Dict[str, Any]]:
        """获取信号处理结果"""
        return self.signal_processing_results
    
    def generate_performance_report(self) -> Dict[str, Any]:
        """生成性能报告"""
        return self.performance_analyzer.generate_report(self.signal_processing_results)