import numpy as np
import time
from typing import Dict, List, Any, Tuple
from radarsimpy.simulator import sim_radar,sim_rcs

from ..processing import SignalProcessingPipeline, SignalProcessingConfig
from ..analysis import PerformanceAnalyzer, ClutterAnalyzer, DetectionAnalyzer
from .radar_system import RadarSystemBuilder
import radarsimpy.processing as proc
from scipy.constants import speed_of_light
from scipy import signal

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
        # print(targets_state)
        # 创建仿真目标
        # simulation_targets = self._create_simulation_targets(targets_state)
        # simulation_targets = simulation_targets[:2]  # 限制目标数量
        
        tower_target = {
            "model": "data/wind_turbine_models/wind_turbine_tower.stl",
            "unit": "m",
            "location": (800, 0, 0),
            "rotation": [0, 0, 0],  # 塔筒不旋转
            "rotation_rate": (0, 0, 0)
        }
        
        rotor_target = {
            "model": "data/wind_turbine_models/wind_turbine_rotor.stl",
            # "model": "data/wind_turbine_models/turbine1.stl",
            "unit": "m", 
            "location": (800, 0, 80),  # 风轮在塔筒顶部
            "rotation": [0, 100 * self.radar_system.time_prop["timestamp"], 0],
            "rotation_rate": (0, 0, 0)
        }        

        target_2 = dict(location=(1500, 0, 100), speed=(15 , 0, 0), rcs=5, phase=0)
        target_3 = dict(location=(2000, 0, 100), speed=(30 , 0, 0), rcs=10, phase=0)
        # simulation_targets = [target_1, target_2, target_3]
        simulation_targets = [tower_target, rotor_target, target_2, target_3] 
        simulation_targets = [rotor_target, target_2, target_3] 
        simulation_targets = [rotor_target,target_2] 
        
        # 执行雷达仿真
        tic = time.time()
        data = sim_radar(
            radar=self.radar_system,
            targets=simulation_targets,
            density=0.25
        )
        toc = time.time()
        print('simulation_time:',  (toc - tic))
        return {
            'time': timeit,
            'simulation_time': toc - tic,
            'baseband_data': data['baseband'],
            'noise_data': data["noise"],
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
                "unit": "m",
                'location': turbine_location,
                'rotation': [0, turbine['rotation_speed_rads'], 0],
                "rotation_rate": (0, 0, 0),
                'speed': (0, 0, 0),
                # 'rcs': turbine['rcs_model'],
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
        data_with_noise =base_result['baseband_data']  + base_result['noise_data']
        signal_processing_result = self.signal_pipeline.process(
            data_with_noise, 
            self.radar_system
        )
        
        # 目标检测
        detection_result = self.detection_analyzer.perform_detection(
            signal_processing_result, 
            targets_state
        )
        
        # 杂波分析
        clutter_analysis = self.clutter_analyzer.analyze(signal_processing_result)

        window_types = ["rectangular", "hamming", "hanning",
                        "blackman", "chebyshev", "kaiser", "taylor"]
        for window_type in window_types:
            # 处理信号
            rd_map = self.process_signals(data_with_noise, window_type)
            # rd_map = signal_processing_result#self.process_signals(baseband, window_type)

            self.plot_rd_map(
                rd_map=rd_map,
                title=f"Radar Range-Doppler Map{window_type}",
                cmap="jet",
                save_path=f"outputs/figures/rd_map_{timeit}_{window_type}.png",
                show=True
            )    
        # 合并结果
        enhanced_result = {
            **base_result,
            'signal_processing': signal_processing_result,
            'detections': detection_result,
            'clutter_analysis': clutter_analysis
        }
        
        self.signal_processing_results.append(enhanced_result)
        return enhanced_result
    
    def process_signals(self, baseband: np.ndarray, window_type: str = "hamming") -> np.ndarray:
        """使用窗函数处理雷达信号"""

        # 计算每个脉冲的采样点数
        # type: ignore
        samples_per_pulse = self.radar_system.sample_prop["samples_per_pulse"] # type: ignore
        # type: ignore
        pulses = self.radar_system.radar_prop["transmitter"].waveform_prop["pulses"] # type: ignore

        # 根据选择的窗函数类型创建窗函数
        if window_type.lower() == "hamming":
            range_window = signal.windows.hamming(samples_per_pulse, sym=True)
            dop_window = signal.windows.hamming(pulses, sym=True)
        elif window_type.lower() == "hanning":
            range_window = signal.windows.hann(samples_per_pulse, sym=True)
            dop_window = signal.windows.hann(pulses, sym=True)
        elif window_type.lower() == "blackman":
            range_window = signal.windows.blackman(samples_per_pulse, sym=True)
            dop_window = signal.windows.blackman(pulses, sym=True)
        elif window_type.lower() == "chebyshev":
            range_window = signal.windows.chebwin(samples_per_pulse, at=60)
            dop_window = signal.windows.chebwin(pulses, at=60)
        elif window_type.lower() == "kaiser":
            range_window = signal.windows.kaiser(samples_per_pulse, beta=8)
            dop_window = signal.windows.kaiser(pulses, beta=8)
        elif window_type.lower() == "taylor":
            range_window = signal.windows.taylor(
                samples_per_pulse, nbar=3, sll=40)
            dop_window = signal.windows.taylor(pulses, nbar=3, sll=40)
        else:  # 矩形窗（无窗）
            range_window = None
            dop_window = None

        # 进行距离-多普勒FFT
        range_fft_points = samples_per_pulse
        rd_map = proc.range_doppler_fft(
            baseband,
            rwin=range_window ,
            dwin=dop_window,
            rn=range_fft_points, # type: ignore
            dn=pulses
            )

        # 应用fftshift将零多普勒移到中心
        rd_map = np.fft.fftshift(rd_map, axes=1)

        return rd_map.squeeze(0)    
    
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
    
    def smart_colorbar_ticks(self, data, vmin=None, vmax=None):
        """
        智能选择颜色条刻度
        """
        if vmin is None:
            vmin = np.min(data)
        if vmax is None:
            vmax = np.max(data)

        # 计算数据范围
        data_range = vmax - vmin

        # 根据范围选择刻度间隔
        if data_range > 60:
            step = 10
        elif data_range > 30:
            step = 5
        elif data_range > 15:
            step = 2
        else:
            step = 1

        # 确保刻度从整数开始
        start = np.floor(vmin / step) * step
        end = np.ceil(vmax / step) * step

        # 生成刻度
        ticks = np.arange(start, end + step, step)

        # 过滤超出范围的刻度
        ticks = ticks[(ticks >= vmin) & (ticks <= vmax)]

        # 生成标签
        tick_labels = []
        for tick in ticks:
            if tick.is_integer():
                tick_labels.append(f"{int(tick)}")
            else:
                tick_labels.append(f"{tick:.1f}")

        return ticks, tick_labels
    def plot_rd_map(self, rd_map: np.ndarray = None, title: str = "Optimized Radar Range-Doppler Map",  # type: ignore
                    figsize: tuple = (12, 8), cmap: str = "jet",
                    save_path: str = None, show: bool = True):  # type: ignore
        """
        绘制专业级距离-多普勒图(RD图)
        """
        import matplotlib.pyplot as plt

        if rd_map is None and self.last_obs is not None:
            rd_map = self.last_obs['rd_map']
        elif rd_map is None:
            raise ValueError("No RD map available to plot")

        # 获取雷达参数
        params = self.get_current_radar_params()

        # 使用计算出的最大不模糊速度
        max_doppler_velocity = params['max_unambiguous_velocity']
        max_range = 3000

        # 计算波长
        wavelength = params['wavelength']

        # 计算距离和速度分辨率
        range_resolution = params['range_resolution']
        velocity_resolution = params['velocity_resolution']

        # 计算幅度(取绝对值)
        magnitude = np.abs(rd_map)

        # 创建图表和坐标轴
        fig, ax = plt.subplots(figsize=figsize)

        # 使用对数尺度显示(更好地展示动态范围)
        log_magnitude = 10 * np.log10(magnitude + 1e-9)  # 转换为dB尺度

        vmin = np.min(log_magnitude)
        vmax = np.max(log_magnitude)

        # 创建热图 - 使用物理单位作为范围
        # 注意：由于我们使用了fftshift，速度轴应该从负最大速度到正最大速度
        im = ax.imshow(log_magnitude,
                       aspect='auto',
                       cmap=cmap,
                       origin='lower',
                       interpolation='nearest',
                       vmin=vmin,
                       vmax=vmax,
                       extent=[0, max_range, -max_doppler_velocity, max_doppler_velocity])  # type: ignore

        # 添加颜色条 计算数据的动态范围
        ticks, tick_labels = self.smart_colorbar_ticks(
            log_magnitude, vmin=vmin, vmax=vmax)

        # 添加颜色条
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label('Magnitude (dB)', fontsize=12)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels(tick_labels)

        # 设置坐标轴标签
        ax.set_xlabel('Range (m)', fontsize=12)
        ax.set_ylabel('Velocity (m/s)', fontsize=12)

        x_ticks = np.arange(0, max_range + 1, 500)
        x_labels = [str(int(tick)) for tick in x_ticks]
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)

        y_ticks = np.arange(-max_doppler_velocity,
                            max_doppler_velocity + 1, 10)
        y_labels = [f"{y:.1f}" for y in y_ticks]
        ax.set_yticks(y_ticks)
        ax.set_yticklabels(y_labels)

        # 添加网格
        ax.grid(True, linestyle='--', alpha=0.3, color='gray')

        # 添加标题
        ax.set_title(title, fontsize=14, pad=20)

        # 添加零多普勒线
        ax.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.8)
        ax.text(max_range * 0.02, max_doppler_velocity * 0.02,
                'Zero Doppler', color='r', fontsize=11, weight='bold')

        # 添加距离刻度标记 - 每100米标记一次
        for distance in range(0, int(max_range) + 100, 100):
            if distance <= max_range:
                ax.axvline(x=distance, color='white', linestyle=':', alpha=0.5)

        # 添加雷达参数信息 - 与图片完全一致
        param_text = (
            f"fc: {params['center_frequency']/1e9:.1f} GHz\n"
            f"Bandwidth: {params['bandwidth']/1e6:.1f} MHz\n"
            f"pulse_width: {params['pulse_width'] * 1e6:.1f} us\n"
            f"PRF: {params['prf']/1e3:.1f} kHz\n"
            f"Pulses: {params['pulses']} \n"
            f"tx_power: {params['tx_power']} W\n"
            f"sampling_rate: {params['sampling_rate']/1e6:.1f} MHz\n"
            f"samples_per_pulse: {params['samples_per_pulse']} \n"
            f"wavelength: {params['wavelength']:.3f} m\n"
            f"max_unambiguous_range: {params['max_unambiguous_range']/1000:.1f} KM\n"
            f"max_unambiguous_velocity: {params['max_unambiguous_velocity']:.1f} m/s\n"
            f"Range Res: {range_resolution:.2f} m\n"
            f"Velocity Res: {velocity_resolution:.2f} m/s"
        )
        ax.text(0.02, 0.98, param_text, transform=ax.transAxes,
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.6))

        # 优化布局
        plt.tight_layout()

        # 保存图像
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')

        plt.close()

        return fig
    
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