# 初始化分析器
from typing import Any, Dict

import yaml
from wind_farm_radar_impact.simulation.radar_system import RadarSystemBuilder
# from wind_farm_radar_impact.simulation.windfarm_impct import WindFarmImpactAnalyzer
from wind_farm_radar_impact.simulation.windfarm_impct_with_image import WindFarmImpactAnalyzer


def _load_configurations() -> Dict[str, Any]:
    import os
    
    config_dir = "config"
    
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
        filepath = os.path.join(config_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'r', encoding='utf-8') as f:
                configs[key] = yaml.safe_load(f)
        else:
            print(f"警告: 配置文件 {filepath} 不存在")
    
    return configs 
def main():
    # 构建雷达系统
    # 获取雷达位置
    configs = _load_configurations()
    radar_config = configs['radar_sites']['radar_sites'][0]
    radar_builder = RadarSystemBuilder(radar_config)
    radar_builder.validate_config()
    radar_system = radar_builder.build_radar_system()
    analyzer = WindFarmImpactAnalyzer(radar_system)

    # 创建风电场（5x5排列，间距250米）
    analyzer.create_wind_farm_grid(
        center_location=(5000, 0, 100),
        rows=5, cols=5,
        spacing=250
    )

    # 定义分析目标
    target_locations = [
        (800, 0, 100),    # 近距，可能被严重遮挡
        (2000, 0, 100),   # 中距
        (4000, 0, 100),   # 风电场前方
        (6000, 0, 100),   # 风电场后方
        (5000, 500, 100), # 侧向
    ]

    # 进行分析
    print("开始风电场影响分析...")
    # all_metrics = analyzer.analyze_multiple_targets(target_locations, density=0.2) # type: ignore
    
    # 生成综合分析报告
    report = analyzer.generate_comprehensive_report(
        target_locations=target_locations, # type: ignore
        filename_prefix="风电场影响综合分析报告",
        density=0.2,
        save_plots=True,
        plot_dir="outputs/figures"
    )
    
    print("\n系统功能演示完成!")  

    # # 保存结果
    # analyzer.save_results("complete_wind_farm_analysis")

    # # 生成报告
    # analyzer.generate_summary_report()
    # analyzer.plot_results("analysis_results.png")
    # analyzer.generate_markdown_report("wind_farm_analysis.md")    

    # # 获取DataFrame进行进一步分析
    # df = analyzer.results_to_dataframe()
    # print(f"\n分析完成，共处理 {len(df)} 个目标")
    # print("数据框列名:", df.columns.tolist())

if __name__ == "__main__":
    main()