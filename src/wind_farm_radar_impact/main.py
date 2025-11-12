import os
import yaml
import numpy as np
from typing import Dict, Any
from wind_farm_radar_impact.core.config_manager import ConfigManager
from wind_farm_radar_impact.geo.wind_farm_manager import WindFarmManager
from wind_farm_radar_impact.geo.coordinate_transformer import CoordinateTransformer
from wind_farm_radar_impact.simulation.target_manager import TargetManager
from wind_farm_radar_impact.simulation.radar_simulator import WindFarmRadarSimulator
from wind_farm_radar_impact.analysis.impact_assessor import WindFarmImpactAssessor
from wind_farm_radar_impact.analysis.report_generator import ReportGenerator
import pprint

class OffshoreWindFarmRadarImpactAssessment:
    """海上风电场雷达影响评估系统"""
    
    def __init__(self, config_dir: str = "config"):
        self.config_dir = config_dir
        self.configs = self._load_configurations()
        self.initialize_system()
    
    def _load_configurations(self) -> Dict[str, Any]:
        """加载配置文件"""
        config_files = {
            'wind_farm': 'wind_farm.yaml',
            'radar_sites': 'radar_sites.yaml', 
            'targets': 'targets.yaml',
            'evaluation': 'evaluation.yaml'
        }
        
        configs = {}
        for key, filename in config_files.items():
            filepath = os.path.join(self.config_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                configs[key] = yaml.safe_load(f)
        
        return configs
    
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
        
        # 初始化仿真器
        self.radar_simulator = WindFarmRadarSimulator(
            radar_config, self.wind_farm_manager, self.target_manager
        )
        
        # 初始化评估器
        self.impact_assessor = WindFarmImpactAssessor(
            self.configs['evaluation']
        )
        
        # 初始化报告生成器
        # report_config_manager = ConfigManager("config/evaluation.yaml")
        # self.report_generator = ReportGenerator(report_config_manager)
    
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
        
        # 3. 影响评估
        print("\n3. 执行影响评估...")
        impact_assessment = self.impact_assessor.assess_impact(
            baseline_results, wind_farm_results
        )
        
        # 4. 生成报告
        print("\n4. 生成评估报告...")
        # report = self.report_generator.generate_comprehensive_report(
        #     baseline_results, wind_farm_results, impact_assessment
        # )
        
        # 5. 保存结果
        print("\n5. 保存评估结果...")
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
        original_turbines = self.wind_farm_manager.turbines
        self.wind_farm_manager.turbines = []
        
        # 运行仿真
        cc=pprint.pformat(self.configs['targets'],indent=2)
        print(cc)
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
    
    def run_sensitivity_analysis(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """运行敏感性分析"""
        print("执行敏感性分析...")
        
        sensitivity_results = {}
        
        # 分析不同参数的影响
        for param_name, param_values in parameters.items():
            print(f"分析参数: {param_name}")
            param_results = []
            
            for value in param_values:
                print(f"  值: {value}")
                
                # 修改参数
                self._set_parameter(param_name, value)
                
                # 运行仿真
                results = self.run_wind_farm_simulation("scenario_1")
                param_results.append({
                    'value': value,
                    'results': results
                })
            
            sensitivity_results[param_name] = param_results
        
        return sensitivity_results
    
    def _set_parameter(self, param_name: str, value: Any):
        """设置参数值"""
        # 实现参数设置逻辑
        if param_name == "wind_farm_layout":
            # 修改风电场布局
            pass
        elif param_name == "radar_frequency":
            # 修改雷达频率
            pass
        # ... 其他参数
    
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
            'configurations': self.configs
        }
        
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

def main():
    """主函数"""
    # 初始化评估系统
    assessment_system = OffshoreWindFarmRadarImpactAssessment("config")
    
    # 运行完整评估
    results = assessment_system.run_complete_assessment("scenario_1")
    
    # 打印摘要
    assessment_system.print_summary(results['impact_assessment'])
    
    return results

if __name__ == "__main__":
    results = main()
