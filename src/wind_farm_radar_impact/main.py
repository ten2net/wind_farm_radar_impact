import os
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
from wind_farm_radar_impact.visualization.radar_visualizer import RadarVisualizer, SignalVisualizer
import pprint
import matplotlib.pyplot as plt

class OffshoreWindFarmRadarImpactAssessment:
    """海上风电场雷达影响评估系统"""
    
    def __init__(self, config_dir: str = "config", use_enhanced_simulator: bool = True):
        self.config_dir = config_dir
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
                print(f"警告: 配置文件 {filepath} 不存在")
        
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
       
        # 根据选择初始化仿真器
        if self.use_enhanced_simulator:
            print("使用增强版雷达仿真器 (EnhancedWindFarmRadarSimulator)")
            self.radar_simulator = EnhancedWindFarmRadarSimulator(
                radar_config, self.wind_farm_manager, self.target_manager,
                signal_processing_config=signal_processing_config
            )
        else:
            print("使用基础版雷达仿真器 (WindFarmRadarSimulator)")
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
    
    def run_complete_assessment(self, scenario_id: str = "scenario_1") -> Dict[str, Any]:
        """运行完整评估流程"""
        print("=" * 60)
        print("海上风电场雷达影响评估系统")
        print("=" * 60)
        
        # 1. 基准仿真（无风电场）
        print("\n1. 执行基准仿真（无风电场）...")
        baseline_results = self.run_baseline_simulation(scenario_id)
        
        # 2. 风电场仿真
        print("\n2. 执行风电场场景仿真...")
        wind_farm_results = self.run_wind_farm_simulation(scenario_id)
        
        # 3. 信号处理分析（仅增强版仿真器）
        if self.use_enhanced_simulator:
            print("\n3. 执行信号处理分析...")
            self.analyze_signal_processing_results(wind_farm_results)
        
        # 4. 影响评估
        print("\n4. 执行影响评估...")
        impact_assessment = self.impact_assessor.assess_impact(
            baseline_results, wind_farm_results
        )
        
        # 5. 生成报告
        print("\n5. 生成评估报告...")
        report = self.report_generator.generate_comprehensive_report(
            baseline_results, wind_farm_results, impact_assessment
        )
        
        # 6. 可视化结果
        if self.use_enhanced_simulator:
            print("\n6. 生成可视化结果...")
            self.generate_visualizations(baseline_results, wind_farm_results)
        
        # 7. 保存结果
        print("\n7. 保存评估结果...")
        self.save_assessment_results(
            baseline_results, wind_farm_results, impact_assessment, report
        )
        
        print("\n评估完成！")
        return {
            'baseline': baseline_results,
            'wind_farm': wind_farm_results,
            'impact_assessment': impact_assessment,
            'report': report
        }
    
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
            print("警告: 只有增强版仿真器支持信号处理分析")
            return
        
        # 获取信号处理结果
        if hasattr(self.radar_simulator, 'get_processing_results'):
            processing_results = self.radar_simulator.get_processing_results()
            
            # 打印信号处理摘要
            self.print_signal_processing_summary(processing_results)
            
            # 生成性能报告
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance_report = self.radar_simulator.generate_performance_report()
                self.print_performance_report(performance_report)
    
    def print_signal_processing_summary(self, processing_results):
        """打印信号处理摘要"""
        if not processing_results:
            print("无信号处理结果可用")
            return
        
        # 分析第一个时间步的结果
        first_result = processing_results[0]
        signal_processing = first_result.get('signal_processing', {})
        
        print("\n" + "=" * 60)
        print("信号处理结果摘要")
        print("=" * 60)
        
        # 处理级别信息
        processing_level = signal_processing.get('processing_level', 'unknown')
        print(f"处理级别: {processing_level}")
        
        # 检测结果
        detections = first_result.get('detections', {})
        detection_count = len(detections.get('associated_detections', []))
        print(f"检测目标数量: {detection_count}")
        
        # 杂波分析
        clutter_analysis = first_result.get('clutter_analysis', {})
        clutter_power = clutter_analysis.get('mean_power', 0)
        print(f"平均杂波功率: {clutter_power:.2f} dB")
        
        # CFAR检测信息
        if 'cfar_detections' in signal_processing:
            cfar_info = signal_processing['cfar_detections']
            algorithm = cfar_info.get('algorithm', 'unknown')
            print(f"CFAR算法: {algorithm}")
        
        # DOA估计信息
        if 'doa_estimates' in signal_processing:
            doa_info = signal_processing['doa_estimates']
            if doa_info.get('available', False):
                doa_angles = doa_info.get('doa_angles', [])
                print(f"DOA估计角度: {doa_angles}")
    
    def print_performance_report(self, performance_report):
        """打印性能报告"""
        print("\n" + "=" * 60)
        print("性能报告")
        print("=" * 60)
        
        for key, value in performance_report.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")
    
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
            processing_results = self.radar_simulator.get_processing_results()
            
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
        
        print("可视化结果已保存到 outputs/ 目录")
    
    def run_sensitivity_analysis(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """运行敏感性分析"""
        print("执行敏感性分析...")
        
        sensitivity_results = {}
        
        # 分析不同信号处理参数的影响
        for param_name, param_values in parameters.items():
            print(f"分析参数: {param_name}")
            param_results = []
            
            for value in param_values:
                print(f"  值: {value}")
                
                # 修改信号处理参数
                if hasattr(self.radar_simulator, 'set_processing_level'):
                    # 这里可以根据参数名称设置不同的处理级别
                    if param_name == "processing_level":
                        self.radar_simulator.set_processing_level(value)
                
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
            print("只有增强版仿真器支持处理级别比较")
            return {}
        
        processing_levels = [
            SignalProcessingLevel.BASIC,
            SignalProcessingLevel.STANDARD, 
            SignalProcessingLevel.ADVANCED
        ]
        
        comparison_results = {}
        
        for level in processing_levels:
            print(f"\n测试处理级别: {level.value}")
            
            # 设置处理级别
            self.radar_simulator.set_processing_level(level)
            
            # 运行仿真
            results = self.run_wind_farm_simulation("scenario_1")
            
            # 获取性能指标
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance = self.radar_simulator.generate_performance_report()
                comparison_results[level.value] = {
                    'results': results,
                    'performance': performance
                }
        
        # 打印比较结果
        self.print_processing_comparison(comparison_results)
        return comparison_results
    
    def print_processing_comparison(self, comparison_results):
        """打印处理级别比较结果"""
        print("\n" + "=" * 60)
        print("处理级别性能比较")
        print("=" * 60)
        
        for level, data in comparison_results.items():
            performance = data.get('performance', {})
            avg_time = performance.get('average_processing_time', 0)
            total_detections = performance.get('total_detections', 0)
            
            print(f"\n{level.upper()}:")
            print(f"  平均处理时间: {avg_time:.4f} 秒")
            print(f"  总检测数量: {total_detections}")
    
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
            processing_results = self.radar_simulator.get_processing_results()
            data['signal_processing_results'] = processing_results
            
            if hasattr(self.radar_simulator, 'generate_performance_report'):
                performance_report = self.radar_simulator.generate_performance_report()
                data['performance_report'] = performance_report
        
        with open(f"{output_dir}/assessment_results_{timestamp}.pkl", 'wb') as f:
            pickle.dump(data, f)
        
        # 保存JSON报告
        with open(f"{output_dir}/assessment_report_{timestamp}.json", 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"结果已保存到: {output_dir}/assessment_results_{timestamp}.pkl")
    
    def print_summary(self, impact_assessment: Dict[str, Any]):
        """打印评估摘要"""
        print("\n" + "=" * 60)
        print("评估摘要")
        print("=" * 60)
        
        overall_impact = impact_assessment.get('overall_impact_level', 'unknown')
        pd_impact = impact_assessment.get('detection_performance_impact', {})
        far_impact = impact_assessment.get('false_alarm_impact', {})
        
        print(f"总体影响等级: {overall_impact.upper()}")
        print(f"检测概率降低: {pd_impact.get('pd_reduction', 0):.1%}")
        print(f"虚警率增加: {far_impact.get('far_increase', 0):.1f}倍")
        print(f"检测性能影响: {pd_impact.get('impact_level', 'unknown')}")
        print(f"虚警影响: {far_impact.get('impact_level', 'unknown')}")
        
        # 如果使用增强版仿真器，显示信号处理相关信息
        if self.use_enhanced_simulator and hasattr(self.radar_simulator, 'generate_performance_report'):
            performance_report = self.radar_simulator.generate_performance_report()
            print(f"\n信号处理性能:")
            print(f"  平均处理时间: {performance_report.get('average_processing_time', 0):.4f} 秒")
            print(f"  总检测数量: {performance_report.get('total_detections', 0)}")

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
    
    return results

if __name__ == "__main__":
    results = main()