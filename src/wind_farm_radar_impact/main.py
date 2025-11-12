import os
from idna import encode
from matplotlib.font_manager import json_dump
import yaml
import numpy as np
from typing import Dict, Any
from wind_farm_radar_impact.core.config_manager import ConfigManager
from wind_farm_radar_impact.geo.wind_farm_manager import WindFarmManager
from wind_farm_radar_impact.geo.coordinate_transformer import CoordinateTransformer
from wind_farm_radar_impact.processing.config import SignalProcessingLevel
from wind_farm_radar_impact.simulation.target_manager import TargetManager
from wind_farm_radar_impact.simulation import WindFarmRadarSimulator, EnhancedWindFarmRadarSimulator
from wind_farm_radar_impact.processing import get_default_signal_processing_config, SignalProcessingConfig, SignalProcessingLevel, CFARType, DOAType
from wind_farm_radar_impact.analysis.impact_assessor import WindFarmImpactAssessor
from wind_farm_radar_impact.analysis.report_generator import ReportGenerator
from wind_farm_radar_impact.visualization import PerformancePlotter, RadarVisualizer, SignalVisualizer
import matplotlib.pyplot as plt
import logging

plt.rcParams['font.sans-serif'] = ['SimHei']  # 或 ['Microsoft YaHei'] 微软雅黑 等
plt.rcParams['axes.unicode_minus'] = False   # 解决负号 '-' 显示为方块的问题

class OffshoreWindFarmRadarImpactAssessment:
    """海上风电场雷达影响评估系统"""
    
    def __init__(self, config_dir: str = "config", use_enhanced_simulator: bool = True):
        self.config_dir = config_dir
        # 设置日志
        self._setup_logging()  
                
        self.use_enhanced_simulator = use_enhanced_simulator
        self.configs = self._load_configurations()
        self.initialize_system()
    
    def _load_configurations(self) -> Dict[str, Any]:
        """加载配置文件"""
        config_files = {
            'wind_farm': 'wind_farm.yaml',
            'radar_sites': 'radar_sites.yaml', 
            'targets': 'targets.yaml',
            'evaluation': 'evaluation.yaml',
            'signal_processing': 'signal_processing.yaml'  # 新增信号处理配置
        }
        
        configs = {}
        for key, filename in config_files.items():
            filepath = os.path.join(self.config_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, 'r', encoding='utf-8') as f:
                    configs[key] = yaml.safe_load(f)
            else:
                self.logger.info(f"警告: 配置文件 {filepath} 不存在")
        
        return configs  

    def _create_signal_processing_config(self) -> SignalProcessingConfig:
        """创建信号处理配置"""
        # 从配置文件加载或使用默认配置
        if 'signal_processing' in self.configs:
            sp_config = self.configs['signal_processing']
            
            # 确保参数类型正确
            cfar_params = sp_config.get('cfar_params', {})
            if 'pfa' in cfar_params:
                cfar_params['pfa'] = float(cfar_params['pfa'])
            if 'guard' in cfar_params:
                cfar_params['guard'] = [int(g) for g in cfar_params['guard']]
            if 'trailing' in cfar_params:
                cfar_params['trailing'] = [int(t) for t in cfar_params['trailing']]
            
            return SignalProcessingConfig(
                level=SignalProcessingLevel(sp_config.get('level', 'standard')),
                cfar_type=CFARType(sp_config.get('cfar_type', 'ca_2d')),
                doa_type=DOAType(sp_config.get('doa_type', 'music')),
                cfar_params=cfar_params,
                doa_params=sp_config.get('doa_params', {
                    'spacing': 0.5,
                    'scanangles': list(range(-90, 91, 1))
                })
            )
        else:
            # 使用默认配置
            return get_default_signal_processing_config()
    
    def initialize_system(self):
        """初始化系统组件"""
        # 获取雷达位置
        radar_config = self.configs['radar_sites']['radar_sites'][0]
        radar_location = tuple(radar_config['location'])
        
        # 初始化管理器
        self.wind_farm_manager = WindFarmManager(
            self.configs['wind_farm'], radar_location
        )
        
        self.target_manager = TargetManager(
            self.configs['targets'], radar_location
        )   
        
        # 创建信号处理配置
        signal_processing_config = self._create_signal_processing_config()  
        
        # 打印信号处理配置信息
        self._print_signal_processing_config_info(signal_processing_config)                   
       
        # 根据选择初始化仿真器
        if self.use_enhanced_simulator:
            self.logger.info("使用增强版雷达仿真器 (EnhancedWindFarmRadarSimulator)")
            self.radar_simulator = EnhancedWindFarmRadarSimulator(
                radar_config, self.wind_farm_manager, self.target_manager,
                signal_processing_config=signal_processing_config
            )
        else:
            self.logger.info("使用基础版雷达仿真器 (WindFarmRadarSimulator)")
            self.radar_simulator = WindFarmRadarSimulator(
                radar_config, self.wind_farm_manager, self.target_manager
            )
        
        # 初始化评估器
        self.impact_assessor = WindFarmImpactAssessor(
            self.configs['evaluation']
        )
        
        # 初始化报告生成器
        evaluation_config = self.configs['evaluation']
        self.report_generator = ReportGenerator(evaluation_config)
        
        # 初始化可视化工具
        self.radar_visualizer = RadarVisualizer()
        self.signal_visualizer = SignalVisualizer()
        self.performance_plotter = PerformancePlotter()  
        
        # 创建输出目录
        self.output_dir = "outputs"
        sub_dirs=["data","figures","reports"]
        for dir in sub_dirs:
            os.makedirs(f"{self.output_dir}/{dir}", exist_ok=True)      
        
    def _setup_logging(self):
        """设置日志"""
        self.log_dir="logs"
        os.makedirs("self.log_dir", exist_ok=True)      
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[
                logging.FileHandler(f"{self.log_dir}/wind_farm_radar_impact_system.log"),
                # logging.StreamHandler()
            ],
            force=True
            
        )
        self.logger = logging.getLogger(__name__)              
    
    def _print_signal_processing_config_info(self, config: SignalProcessingConfig):
        self.logger.info("打印信号处理配置信息>>>>>>>>>>>>")
        """打印信号处理配置信息"""
        self.logger.info("\n信号处理配置:")
        self.logger.info(f"  处理级别: {config.level.value}")
        self.logger.info(f"  CFAR算法: {config.cfar_type.value}")
        self.logger.info(f"  DOA算法: {config.doa_type.value}")
        self.logger.info(f"  CFAR参数: {config.cfar_params}")
        if 'scanangles' in config.doa_params:
            scanangles = config.doa_params['scanangles']
            if hasattr(scanangles, 'min') and hasattr(scanangles, 'max'):
                self.logger.info(f"  DOA参数: 扫描角度范围 {scanangles.min()}° 到 {scanangles.max()}°")
            else:
                self.logger.info(f"  DOA参数: 扫描角度 {scanangles}")
                    
    def run_complete_assessment(self, scenario_id: str = "scenario_1") -> Dict[str, Any]:
        """运行完整评估流程"""
        self.logger.info("=" * 60)
        self.logger.info("海上风电场雷达影响评估系统")
        self.logger.info("=" * 60)
        
        # 1. 基准仿真（无风电场）
        self.logger.info("\n1. 执行基准仿真（无风电场）...")
        baseline_results = self.run_baseline_simulation(scenario_id)
        
        # 2. 风电场仿真
        self.logger.info("\n2. 执行风电场场景仿真...")
        wind_farm_results = self.run_wind_farm_simulation(scenario_id)
        
        # 3. 信号处理分析（仅增强版仿真器）
        if self.use_enhanced_simulator:
            self.logger.info("\n3. 执行信号处理分析...")
            self.analyze_signal_processing_results(wind_farm_results)
        
        # 4. 影响评估
        self.logger.info("\n4. 执行影响评估...")
        impact_assessment = self.impact_assessor.assess_impact(
            baseline_results, wind_farm_results
        )
        
        # 5. 生成报告
        self.logger.info("\n5. 生成评估报告...")
        report = self.report_generator.generate_comprehensive_report(
            baseline_results, wind_farm_results, impact_assessment
        )
        
        # 6. 可视化结果
        self.logger.info("\n6. 生成可视化结果...")
        self.generate_comprehensive_visualizations(
            baseline_results, wind_farm_results, impact_assessment, report
        )
        
        # 7. 保存结果
        self.logger.info("\n7. 保存评估结果...")
        self.save_assessment_results(
            baseline_results, wind_farm_results, impact_assessment, report
        )
        
        self.logger.info("\n评估完成！")
        return {
            'baseline': baseline_results,
            'wind_farm': wind_farm_results,
            'impact_assessment': impact_assessment,
            'report': report
        }
        
    def generate_comprehensive_visualizations(self, baseline_results: Dict[str, Any], 
                                           wind_farm_results: Dict[str, Any],
                                           impact_assessment: Dict[str, Any],
                                           report: Dict[str, Any]):
        """生成全面的可视化结果"""
        try:
            self.logger.info("\n生成综合可视化结果...")
            
            # 1. 雷达场景可视化
            self._generate_radar_scenario_plots()
            
            # 2. 信号处理结果可视化
            if self.use_enhanced_simulator:
                self._generate_signal_processing_plots(wind_farm_results)
            
            # 3. 检测结果可视化
            self._generate_detection_plots(baseline_results, wind_farm_results)
            
            # 4. 性能对比可视化
            self._generate_performance_comparison_plots(baseline_results, wind_farm_results, impact_assessment)
            
            # 5. 影响评估可视化
            self._generate_impact_assessment_plots(impact_assessment, report)
            
            # 6. 时间序列可视化
            self._generate_time_series_plots(baseline_results, wind_farm_results)
            
            self.logger.info(f"\n所有可视化结果已保存到: {self.output_dir}/")
            
        except Exception as e:
            self.logger.error(f"生成可视化结果失败: {e}")
            self.logger.info(f"可视化失败: {e}")
    
    def _generate_radar_scenario_plots(self):
        """生成雷达场景图"""
        try:
            self.logger.info("  生成雷达场景图...")
            
            # 绘制雷达场景
            fig1 = self.radar_visualizer.plot_radar_scenario(
                self.wind_farm_manager, self.target_manager, current_time=0
            )
            plt.savefig(f"{self.output_dir}/figures/radar_scenario.png", dpi=300, bbox_inches='tight')
            plt.close(fig1)
            
            # 绘制雷达覆盖范围
            if hasattr(self.radar_visualizer, 'plot_radar_coverage'):
                fig2 = self.radar_visualizer.plot_radar_coverage( # type: ignore
                    self.wind_farm_manager, self.target_manager
                )
                plt.savefig(f"{self.output_dir}/figures/radar_coverage.png", dpi=300, bbox_inches='tight')
                plt.close(fig2)
            
        except Exception as e:
            self.logger.error(f"生成雷达场景图失败: {e}")
    
    def _generate_signal_processing_plots(self, wind_farm_results: Dict[str, Any]):
        """生成信号处理结果图"""
        try:
            self.logger.info("  生成信号处理结果图...")
            
            if not hasattr(self.radar_simulator, 'get_processing_results'):
                self.logger.info("    警告: 仿真器不支持信号处理结果获取")
                return
            
            processing_results = self.radar_simulator.get_processing_results() # type: ignore
            if not processing_results:
                self.logger.info("    警告: 无信号处理结果可用")
                return
            
            # 使用第一个时间步的结果
            first_result = processing_results[0]
            signal_processing = first_result.get('signal_processing', {})
            
            # 1. 距离-多普勒图
            if 'range_doppler_db' in signal_processing:
                rd_map = signal_processing['range_doppler_db']
                fig1 = self.signal_visualizer.plot_range_doppler(rd_map, time_step=0)
                if fig1 is not None:
                    plt.savefig(f"{self.output_dir}/figures/range_doppler.png", dpi=300, bbox_inches='tight')
                    plt.close(fig1)
            
            # 2. CFAR检测结果
            if 'cfar_detections' in signal_processing and 'range_doppler_db' in signal_processing:
                cfar_result = signal_processing['cfar_detections']
                rd_map = signal_processing['range_doppler_db']
                fig2 = self.signal_visualizer.plot_cfar_detections(rd_map, cfar_result)
                if fig2 is not None:
                    plt.savefig(f"{self.output_dir}/figures/cfar_detections.png", dpi=300, bbox_inches='tight')
                    plt.close(fig2)
            
            # 3. DOA估计结果
            if 'doa_estimates' in signal_processing:
                doa_result = signal_processing['doa_estimates']
                if doa_result.get('available', False) and 'spectrum' in doa_result:
                    doa_spectrum = doa_result['spectrum']
                    scanangles = self.radar_simulator.signal_processing_config.doa_params.get('scanangles',  # type: ignore
                                                                                             np.arange(-90, 91, 1))
                    fig3 = self.signal_visualizer.plot_doa_spectrum(doa_spectrum, scanangles)
                    if fig3 is not None:
                        plt.savefig(f"{self.output_dir}/figures/doa_spectrum.png", dpi=300, bbox_inches='tight')
                        plt.close(fig3)
            
            # 4. 距离剖面图
            if hasattr(self.signal_visualizer, 'plot_range_profile') and 'range_profile_db' in signal_processing:
                range_profile = signal_processing['range_profile_db']
                fig4 = self.signal_visualizer.plot_range_profile(range_profile)
                if fig4 is not None:
                    plt.savefig(f"{self.output_dir}/figures/range_profile.png", dpi=300, bbox_inches='tight')
                    plt.close(fig4)
            
        except Exception as e:
            self.logger.error(f"生成信号处理结果图失败: {e}")
    
    def _generate_detection_plots(self, baseline_results: Dict[str, Any], 
                                wind_farm_results: Dict[str, Any]):
        """生成检测结果图"""
        try:
            self.logger.info("  生成检测结果图...")
            
            # 1. 检测数量随时间变化
            if 'timesteps' in wind_farm_results:
                detection_results = [step.get('detections', {}) for step in wind_farm_results['timesteps']]
                fig1 = self.radar_visualizer.plot_detection_results(detection_results)
                if fig1 is not None:
                    plt.savefig(f"{self.output_dir}/figures/detection_count_vs_time.png", dpi=300, bbox_inches='tight')
                    plt.close(fig1)
            
            # 2. 检测阈值对比
            if 'timesteps' in baseline_results and 'timesteps' in wind_farm_results:
                baseline_thresholds = [step.get('detections', {}).get('detection_threshold', 0) 
                                    for step in baseline_results['timesteps']]
                wind_farm_thresholds = [step.get('detections', {}).get('detection_threshold', 0) 
                                      for step in wind_farm_results['timesteps']]
                
                if len(baseline_thresholds) > 0 and len(wind_farm_thresholds) > 0:
                    fig2, ax = plt.subplots(figsize=(10, 6))
                    times = list(range(len(baseline_thresholds)))
                    
                    ax.plot(times, baseline_thresholds, 'b-', label='基准场景', linewidth=2)
                    ax.plot(times, wind_farm_thresholds, 'r-', label='风电场场景', linewidth=2)
                    
                    ax.set_xlabel('时间步')
                    ax.set_ylabel('检测阈值 (dB)')
                    ax.set_title('检测阈值对比')
                    ax.legend()
                    ax.grid(True)
                    
                    plt.tight_layout()
                    plt.savefig(f"{self.output_dir}/figures/detection_threshold_comparison.png", dpi=300, bbox_inches='tight')
                    plt.close(fig2)
            
            # 3. 检测概率对比
            if hasattr(self.radar_visualizer, 'plot_detection_probability'):
                fig3 = self.radar_visualizer.plot_detection_probability(baseline_results, wind_farm_results) # type: ignore
                if fig3 is not None:
                    plt.savefig(f"{self.output_dir}/figures/detection_probability_comparison.png", dpi=300, bbox_inches='tight')
                    plt.close(fig3)
                    
        except Exception as e:
            self.logger.error(f"生成检测结果图失败: {e}")
    
    def _generate_performance_comparison_plots(self, baseline_results: Dict[str, Any], 
                                             wind_farm_results: Dict[str, Any],
                                             impact_assessment: Dict[str, Any]):
        """生成性能对比图"""
        try:
            self.logger.info("  生成性能对比图...")
            
            # 1. 性能指标对比
            performance_metrics = {}
            
            # 从基准结果提取性能指标
            if 'performance_metrics' in baseline_results:
                performance_metrics['baseline'] = baseline_results['performance_metrics']
            
            # 从风电场结果提取性能指标
            if 'performance_metrics' in wind_farm_results:
                performance_metrics['wind_farm'] = wind_farm_results['performance_metrics']
            
            # 从影响评估提取性能指标
            if impact_assessment:
                performance_metrics['impact'] = {
                    'detection_probability_reduction': impact_assessment.get('detection_performance_impact', {}).get('pd_reduction', 0),
                    'false_alarm_increase': impact_assessment.get('false_alarm_impact', {}).get('far_increase', 0)
                }
            
            if performance_metrics:
                fig1 = self.performance_plotter.plot_performance_comparison(performance_metrics)
                if fig1 is not None:
                    plt.savefig(f"{self.output_dir}/figures/performance_comparison.png", dpi=300, bbox_inches='tight')
                    plt.close(fig1)
            
            # 2. 处理时间对比
            if hasattr(self.performance_plotter, 'plot_processing_time_comparison'):
                fig2 = self.performance_plotter.plot_processing_time_comparison(baseline_results, wind_farm_results)
                if fig2 is not None:
                    plt.savefig(f"{self.output_dir}/figures/processing_time_comparison.png", dpi=300, bbox_inches='tight')
                    plt.close(fig2)
            
            # 3. 杂波功率对比
            if hasattr(self.performance_plotter, 'plot_clutter_power_comparison'):
                fig3 = self.performance_plotter.plot_clutter_power_comparison(baseline_results, wind_farm_results)
                if fig3 is not None:
                    plt.savefig(f"{self.output_dir}/figures/clutter_power_comparison.png", dpi=300, bbox_inches='tight')
                    plt.close(fig3)
                    
        except Exception as e:
            self.logger.error(f"生成性能对比图失败: {e}")
    
    def _generate_impact_assessment_plots(self, impact_assessment: Dict[str, Any], 
                                        report: Dict[str, Any]):
        """生成影响评估图"""
        try:
            self.logger.info("  生成影响评估图...")
            
            # 1. 影响等级图
            fig1 = self.performance_plotter.plot_impact_level(impact_assessment)
            if fig1 is not None:
                # 使用更安全的布局调整方法
                self._safe_layout_adjustment(fig1)
                plt.savefig(f"{self.output_dir}/figures/impact_level.png", dpi=300, bbox_inches='tight')
                plt.close(fig1)
                self.logger.info("    ✓ 影响等级图已保存")
            
            # 2. 检测性能影响图
            detection_impact = impact_assessment.get('detection_performance_impact', {})
            if detection_impact:
                # 使用更大的图形尺寸
                fig2, ax = plt.subplots(figsize=(10, 8))  # 增加图形尺寸
                
                metrics = ['pd_reduction', 'range_resolution_degradation', 'doppler_resolution_degradation']
                labels = ['检测概率降低', '距离分辨率退化', '多普勒分辨率退化']
                values = [detection_impact.get(metric, 0) for metric in metrics]
                
                # 转换为百分比
                values = [v * 100 for v in values]
                
                bars = ax.bar(labels, values, color=['red', 'orange', 'yellow'])
                ax.set_ylabel('影响程度 (%)', fontsize=12)
                ax.set_title('检测性能影响评估', fontsize=14, pad=20)  # 增加标题间距
                
                # 设置y轴范围，留出空间给标签
                y_max = max(values) if values else 100
                # ax.set_ylim(0, y_max * 1.2)  # 增加20%的空间
                
                ax.grid(True, axis='y')
                
                # 在柱状图上添加数值标签
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    # 根据值的大小调整标签位置
                    label_y = height + (y_max * 0.05)  # 增加5%的间距
                    ax.text(bar.get_x() + bar.get_width()/2, label_y, 
                        f'{value:.1f}%', ha='center', va='bottom', fontsize=10)
                
                # 使用安全的布局调整
                self._safe_layout_adjustment(fig2)
                plt.savefig(f"{self.output_dir}/figures/detection_performance_impact.png", dpi=300, bbox_inches='tight')
                plt.close(fig2)
                self.logger.info("    ✓ 检测性能影响图已保存")
            
            # 3. 总体影响雷达图
            if hasattr(self.performance_plotter, 'plot_impact_radar'):
                fig3 = self.performance_plotter.plot_impact_radar(impact_assessment)
                if fig3 is not None:
                    self._safe_layout_adjustment(fig3)
                    plt.savefig(f"{self.output_dir}/figures/impact_radar.png", dpi=300, bbox_inches='tight')
                    plt.close(fig3)
                    self.logger.info("    ✓ 总体影响雷达图已保存")
            
            # 4. 虚警率影响图
            false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
            if false_alarm_impact:
                fig4, ax = plt.subplots(figsize=(8, 6))
                
                metrics = ['far_increase', 'false_alarm_rate', 'clutter_power_increase']
                labels = ['虚警率增加倍数', '虚警率 (%)', '杂波功率增加 (dB)']
                values = [
                    false_alarm_impact.get('far_increase', 0),
                    false_alarm_impact.get('false_alarm_rate', 0) * 100,
                    false_alarm_impact.get('clutter_power_increase', 0)
                ]
                
                # 创建条形图
                x_pos = np.arange(len(labels))
                bars = ax.bar(x_pos, values, color=['lightcoral', 'indianred', 'darkred'])
                
                ax.set_xlabel('指标')
                ax.set_ylabel('值')
                ax.set_title('虚警率影响评估')
                ax.set_xticks(x_pos)
                ax.set_xticklabels(labels, rotation=45, ha='right')
                ax.grid(True, axis='y')
                
                # 添加数值标签
                for bar, value in zip(bars, values):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2, height + 0.01 * max(values),
                        f'{value:.2f}', ha='center', va='bottom')
                
                self._safe_layout_adjustment(fig4)
                plt.savefig(f"{self.output_dir}/figures/false_alarm_impact.png", dpi=300, bbox_inches='tight')
                plt.close(fig4)
                self.logger.info("    ✓ 虚警率影响图已保存")
                    
        except Exception as e:
            self.logger.error(f"生成影响评估图失败: {e}")
            self.logger.info(f"    错误: {e}")

    def _safe_layout_adjustment(self, fig):
        """安全的布局调整方法，避免tight_layout警告"""
        try:
            # 首先尝试tight_layout
            fig.tight_layout()
        except Exception as e:
            # 如果tight_layout失败，使用subplots_adjust手动调整
            try:
                fig.subplots_adjust(left=0.1, bottom=0.15, right=0.95, top=0.9, 
                                wspace=0.3, hspace=0.3)
            except Exception as e2:
                # 如果手动调整也失败，记录警告但继续执行
                self.logger.warning(f"布局调整失败: {e2}")
                pass
    
    def _generate_time_series_plots(self, baseline_results: Dict[str, Any], 
                                  wind_farm_results: Dict[str, Any]):
        """生成时间序列图"""
        try:
            self.logger.info("  生成时间序列图...")
            
            # 1. 检测数量时间序列
            if 'timesteps' in baseline_results and 'timesteps' in wind_farm_results:
                baseline_detections = [len(step.get('detections', {}).get('associated_detections', [])) 
                                    for step in baseline_results['timesteps']]
                wind_farm_detections = [len(step.get('detections', {}).get('associated_detections', [])) 
                                      for step in wind_farm_results['timesteps']]
                
                if len(baseline_detections) > 0 and len(wind_farm_detections) > 0:
                    fig1, ax = plt.subplots(figsize=(12, 6))
                    times = list(range(len(baseline_detections)))
                    
                    ax.plot(times, baseline_detections, 'b-', label='基准场景', linewidth=2)
                    ax.plot(times, wind_farm_detections, 'r-', label='风电场场景', linewidth=2)
                    
                    ax.set_xlabel('时间步')
                    ax.set_ylabel('检测数量')
                    ax.set_title('检测数量时间序列')
                    ax.legend()
                    ax.grid(True)
                    
                    plt.tight_layout()
                    plt.savefig(f"{self.output_dir}/figures/detection_time_series.png", dpi=300, bbox_inches='tight')
                    plt.close(fig1)
            
            # 2. 杂波功率时间序列
            if 'timesteps' in baseline_results and 'timesteps' in wind_farm_results:
                baseline_clutter = [step.get('clutter_analysis', {}).get('mean_power', 0) 
                                  for step in baseline_results['timesteps']]
                wind_farm_clutter = [step.get('clutter_analysis', {}).get('mean_power', 0) 
                                   for step in wind_farm_results['timesteps']]
                
                if len(baseline_clutter) > 0 and len(wind_farm_clutter) > 0:
                    fig2, ax = plt.subplots(figsize=(12, 6))
                    times = list(range(len(baseline_clutter)))
                    
                    ax.plot(times, baseline_clutter, 'b-', label='基准场景', linewidth=2)
                    ax.plot(times, wind_farm_clutter, 'r-', label='风电场场景', linewidth=2)
                    
                    ax.set_xlabel('时间步')
                    ax.set_ylabel('平均杂波功率 (dB)')
                    ax.set_title('杂波功率时间序列')
                    ax.legend()
                    ax.grid(True)
                    
                    plt.tight_layout()
                    plt.savefig(f"{self.output_dir}/figures/clutter_power_time_series.png", dpi=300, bbox_inches='tight')
                    plt.close(fig2)
            
            # 3. 处理时间时间序列
            if hasattr(self.performance_plotter, 'plot_processing_time_series'):
                fig3 = self.performance_plotter.plot_processing_time_series(baseline_results, wind_farm_results)
                if fig3 is not None:
                    plt.savefig(f"{self.output_dir}/figures/processing_time_series.png", dpi=300, bbox_inches='tight')
                    plt.close(fig3)
                    
        except Exception as e:
            self.logger.error(f"生成时间序列图失败: {e}")        
    
    def run_baseline_simulation(self, scenario_id: str) -> Dict[str, Any]:
        """运行基准仿真（无风电场）"""
        # 临时移除风电场
        original_turbines = self.wind_farm_manager.turbines.copy()
        self.wind_farm_manager.turbines = []
        
        # 运行仿真
        scenario_config = next(
            (s for s in self.configs['targets']['targets']['scenarios'] if s['id'] == scenario_id),
            self.configs['targets']['targets']['scenarios'][0]
        )
        
        baseline_results = self.radar_simulator.simulate_scenario(
            scenario_id, scenario_config['duration']
        )
        
        # 恢复风电场
        self.wind_farm_manager.turbines = original_turbines
        
        return baseline_results
    
    def run_wind_farm_simulation(self, scenario_id: str) -> Dict[str, Any]:
        """运行风电场场景仿真"""
        scenario_config = next(
            (s for s in self.configs['targets']['targets']['scenarios'] if s['id'] == scenario_id),
            self.configs['targets']['targets']['scenarios'][0]
        )
        
        return self.radar_simulator.simulate_scenario(
            scenario_id, scenario_config['duration']
        )
    
    def analyze_signal_processing_results(self, simulation_results: Dict[str, Any]):
        """分析信号处理结果"""
        if not self.use_enhanced_simulator:
            self.logger.info("警告: 只有增强版仿真器支持信号处理分析")
            return
        
        # 获取信号处理结果
        if hasattr(self.radar_simulator, 'get_processing_results'):
            processing_results = self.radar_simulator.get_processing_results() # type: ignore
            
            # 打印信号处理摘要
            self.print_signal_processing_summary(processing_results)
            
            # 生成性能报告
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance_report = self.radar_simulator.generate_performance_report() # type: ignore
                self.print_performance_report(performance_report)
    
    def print_signal_processing_summary(self, processing_results):
        """打印信号处理摘要"""
        if not processing_results:
            self.logger.info("无信号处理结果可用")
            return
        
        # 分析第一个时间步的结果
        first_result = processing_results[0]
        signal_processing = first_result.get('signal_processing', {})
        
        self.logger.info("\n" + "=" * 60)
        self.logger.info("信号处理结果摘要")
        self.logger.info("=" * 60)
        
        # 处理级别信息
        processing_level = signal_processing.get('processing_level', 'unknown')
        self.logger.info(f"处理级别: {processing_level}")
        
        # 检测结果
        detections = first_result.get('detections', {})
        detection_count = len(detections.get('associated_detections', []))
        self.logger.info(f"检测目标数量: {detection_count}")
        
        # 杂波分析
        clutter_analysis = first_result.get('clutter_analysis', {})
        clutter_power = clutter_analysis.get('mean_power', 0)
        self.logger.info(f"平均杂波功率: {clutter_power:.2f} dB")
        
        # CFAR检测信息
        if 'cfar_detections' in signal_processing:
            cfar_info = signal_processing['cfar_detections']
            algorithm = cfar_info.get('algorithm', 'unknown')
            self.logger.info(f"CFAR算法: {algorithm}")
        
        # DOA估计信息
        if 'doa_estimates' in signal_processing:
            doa_info = signal_processing['doa_estimates']
            if doa_info.get('available', False):
                doa_angles = doa_info.get('doa_angles', [])
                self.logger.info(f"DOA估计角度: {doa_angles}")
    
    def print_performance_report(self, performance_report):
        """打印性能报告"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("性能报告")
        self.logger.info("=" * 60)
        
        for key, value in performance_report.items():
            if isinstance(value, float):
                self.logger.info(f"{key}: {value:.4f}")
            else:
                self.logger.info(f"{key}: {value}")
    
    def generate_visualizations(self, baseline_results: Dict[str, Any], 
                              wind_farm_results: Dict[str, Any]):
        """生成可视化结果"""
        # 绘制雷达场景
        fig1 = self.radar_visualizer.plot_radar_scenario(
            self.wind_farm_manager, self.target_manager, current_time=0
        )
        plt.savefig("outputs/figures/radar_scenario.png", dpi=300, bbox_inches='tight')
        plt.close(fig1)
        
        # 只有增强版仿真器有信号处理结果
        if self.use_enhanced_simulator and hasattr(self.radar_simulator, 'get_processing_results'):
            processing_results = self.radar_simulator.get_processing_results() # type: ignore
            
            if processing_results:
                # 绘制检测结果
                fig2 = self.radar_visualizer.plot_detection_results(processing_results)
                plt.savefig("outputs/figures/detection_results.png", dpi=300, bbox_inches='tight')
                plt.close(fig2)
                
                # 绘制距离-多普勒图
                first_result = processing_results[0]
                if 'signal_processing' in first_result:
                    rd_map = first_result['signal_processing'].get('range_doppler_db')
                    if rd_map is not None:
                        fig3 = self.signal_visualizer.plot_range_doppler(rd_map)
                        plt.savefig("outputs/figures/range_doppler.png", dpi=300, bbox_inches='tight')
                        plt.close(fig3)
        
        self.logger.info("可视化结果已保存到 outputs/ 目录")
    
    def run_sensitivity_analysis(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """运行敏感性分析"""
        self.logger.info("执行敏感性分析...")
        
        sensitivity_results = {}
        
        # 分析不同信号处理参数的影响
        for param_name, param_values in parameters.items():
            self.logger.info(f"分析参数: {param_name}")
            param_results = []
            
            for value in param_values:
                self.logger.info(f"  值: {value}")
                
                # 修改信号处理参数
                if hasattr(self.radar_simulator, 'set_processing_level'):
                    # 这里可以根据参数名称设置不同的处理级别
                    if param_name == "processing_level":
                        self.radar_simulator.set_processing_level(value) # type: ignore
                
                # 运行仿真
                results = self.run_wind_farm_simulation("scenario_1")
                param_results.append({
                    'value': value,
                    'results': results
                })
            
            sensitivity_results[param_name] = param_results
        
        return sensitivity_results
    
    def compare_processing_levels(self):
        """比较不同处理级别的性能"""
        if not self.use_enhanced_simulator:
            self.logger.info("只有增强版仿真器支持处理级别比较")
            return {}
        
        processing_levels = [
            SignalProcessingLevel.BASIC,
            SignalProcessingLevel.STANDARD, 
            SignalProcessingLevel.ADVANCED
        ]
        
        comparison_results = {}
        
        for level in processing_levels:
            self.logger.info(f"\n测试处理级别: {level.value}")
            
            # 设置处理级别
            self.radar_simulator.set_processing_level(level) # type: ignore
            
            # 运行仿真
            results = self.run_wind_farm_simulation("scenario_1")
            
            # 获取性能指标
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance = self.radar_simulator.generate_performance_report() # type: ignore
                comparison_results[level.value] = {
                    'results': results,
                    'performance': performance
                }
        
        # 打印比较结果
        self.print_processing_comparison(comparison_results)
        return comparison_results
    
    def print_processing_comparison(self, comparison_results):
        """打印处理级别比较结果"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("处理级别性能比较")
        self.logger.info("=" * 60)
        
        for level, data in comparison_results.items():
            performance = data.get('performance', {})
            avg_time = performance.get('average_processing_time', 0)
            total_detections = performance.get('total_detections', 0)
            
            self.logger.info(f"\n{level.upper()}:")
            self.logger.info(f"  平均处理时间: {avg_time:.4f} 秒")
            self.logger.info(f"  总检测数量: {total_detections}")
    
    def save_assessment_results(self, baseline_results: Dict[str, Any],
                              wind_farm_results: Dict[str, Any],
                              impact_assessment: Dict[str, Any],
                              report: Dict[str, Any]):
        """保存评估结果"""
        import json
        import pickle
        from datetime import datetime
        
        # 创建输出目录
        output_dir = "outputs"
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 保存数据
        data = {
            'timestamp': timestamp,
            'baseline_results': baseline_results,
            'wind_farm_results': wind_farm_results,
            'impact_assessment': impact_assessment,
            'configurations': self.configs,
            'simulator_type': 'enhanced' if self.use_enhanced_simulator else 'basic'
        }
        
        # 如果使用增强版仿真器，保存信号处理结果
        if self.use_enhanced_simulator and hasattr(self.radar_simulator, 'get_processing_results'):
            processing_results = self.radar_simulator.get_processing_results() # type: ignore
            data['signal_processing_results'] = processing_results
            
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance_report = self.radar_simulator.generate_performance_report() # type: ignore
                data['performance_report'] = performance_report
        
        with open(f"{output_dir}/data/assessment_results_{timestamp}.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        # 保存JSON报告
        with open(f"{output_dir}/data/assessment_report_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"结果已保存到: {output_dir}/data/assessment_results_{timestamp}.*")
    
    def print_summary(self, impact_assessment: Dict[str, Any]):
        """打印评估摘要"""
        self.logger.info("\n" + "=" * 60)
        self.logger.info("评估摘要")
        self.logger.info("=" * 60)
        
        overall_impact = impact_assessment.get('overall_impact_level', 'unknown')
        pd_impact = impact_assessment.get('detection_performance_impact', {})
        far_impact = impact_assessment.get('false_alarm_impact', {})
        
        self.logger.info(f"总体影响等级: {overall_impact.upper()}")
        self.logger.info(f"检测概率降低: {pd_impact.get('pd_reduction', 0):.1%}")
        self.logger.info(f"虚警率增加: {far_impact.get('far_increase', 0):.1f}倍")
        self.logger.info(f"检测性能影响: {pd_impact.get('impact_level', 'unknown')}")
        self.logger.info(f"虚警影响: {far_impact.get('impact_level', 'unknown')}")
        
        # 如果使用增强版仿真器，显示信号处理相关信息
        if self.use_enhanced_simulator and hasattr(self.radar_simulator, 'generate_performance_report'):
            performance_report = self.radar_simulator.generate_performance_report() # type: ignore
            self.logger.info(f"\n信号处理性能:")
            self.logger.info(f"  平均处理时间: {performance_report.get('average_processing_time', 0):.4f} 秒")
            self.logger.info(f"  总检测数量: {performance_report.get('total_detections', 0)}")

def main():
    """主函数"""
    # 初始化评估系统（使用增强版仿真器）
    assessment_system = OffshoreWindFarmRadarImpactAssessment(
        config_dir="config", 
        use_enhanced_simulator=True  # 设置为False可使用基础版仿真器
    )
    
    # 运行完整评估
    results = assessment_system.run_complete_assessment("scenario_1")
    
    # 可选：运行处理级别比较
    # assessment_system.compare_processing_levels()
    
    # 打印摘要
    assessment_system.print_summary(results['impact_assessment'])
 
if __name__ == "__main__":
    main()
