import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from ..geo.wind_farm_manager import WindFarmManager
from ..simulation.target_manager import TargetManager

class WindFarmImpactAssessor:
    """风电场影响评估器"""
    
    def __init__(self, evaluation_config: Dict[str, Any]):
        self.config = evaluation_config
        self.results = {}
    
    def assess_impact(self, baseline_results: Dict[str, Any], 
                     wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """评估风电场影响"""
        print("开始风电场影响评估...")
        
        impact_assessment = {
            'detection_performance_impact': self._assess_detection_impact(
                baseline_results, wind_farm_results
            ),
            'false_alarm_impact': self._assess_false_alarm_impact(
                baseline_results, wind_farm_results
            ),
            'clutter_characterization': self._characterize_clutter(wind_farm_results),
            'spatial_impact_analysis': self._analyze_spatial_impact(wind_farm_results),
            'temporal_impact_analysis': self._analyze_temporal_impact(wind_farm_results),
            'overall_impact_level': self._determine_overall_impact(baseline_results, wind_farm_results)
        }
        
        self.results = impact_assessment
        return impact_assessment
    
    def _assess_detection_impact(self, baseline: Dict[str, Any], wind_farm: Dict[str, Any]) -> Dict[str, Any]:
        """评估检测性能影响"""
        baseline_pd = baseline['performance_metrics']['probability_of_detection']
        wind_farm_pd = wind_farm['performance_metrics']['probability_of_detection']
        
        pd_reduction = (baseline_pd - wind_farm_pd) / baseline_pd if baseline_pd > 0 else 0
        
        impact_level = self._classify_impact_level(
            pd_reduction, 
            self.config['impact_levels'], 
            'pd_reduction'
        )
        
        return {
            'baseline_pd': baseline_pd,
            'wind_farm_pd': wind_farm_pd,
            'pd_reduction': pd_reduction,
            'impact_level': impact_level,
            'significance': 'significant' if pd_reduction > 0.1 else 'moderate'
        }
    
    def _assess_false_alarm_impact(self, baseline: Dict[str, Any], wind_farm: Dict[str, Any]) -> Dict[str, Any]:
        """评估虚警率影响"""
        baseline_far = baseline['performance_metrics']['false_alarm_rate']
        wind_farm_far = wind_farm['performance_metrics']['false_alarm_rate']
        
        if baseline_far > 0:
            far_increase = wind_farm_far / baseline_far
        else:
            far_increase = wind_farm_far * 1000  # 基准为0时的特殊处理
        
        impact_level = self._classify_impact_level(
            far_increase, 
            self.config['impact_levels'], 
            'far_increase'
        )
        
        return {
            'baseline_far': baseline_far,
            'wind_farm_far': wind_farm_far,
            'far_increase': far_increase,
            'impact_level': impact_level,
            'significance': 'significant' if far_increase > 2.0 else 'moderate'
        }
    
    def _characterize_clutter(self, wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """表征风电场杂波特性"""
        clutter_powers = [ts['clutter_power'] for ts in wind_farm_results['timesteps']]
        
        return {
            'mean_clutter_power': float(np.mean(clutter_powers)),
            'clutter_power_std': float(np.std(clutter_powers)),
            'clutter_distribution': self._fit_distribution(clutter_powers),
            'temporal_variation': self._analyze_temporal_variation(clutter_powers)
        }
    
    def _analyze_spatial_impact(self, wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """分析空间影响分布"""
        # 分析不同距离、方位上的影响差异
        return {
            'range_dependent_impact': self._analyze_range_dependence(wind_farm_results),
            'azimuth_dependent_impact': self._analyze_azimuth_dependence(wind_farm_results),
            'impact_hotspots': self._identify_impact_hotspots(wind_farm_results)
        }
    
    def _analyze_temporal_impact(self, wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """分析时间变化影响"""
        detection_rates = []
        false_alarm_rates = []
        
        for timestep in wind_farm_results['timesteps']:
            # 提取时间序列数据
            detections = timestep['detections']['associated_detections']
            detection_rates.append(len(detections))
            # 计算虚警率...
        
        return {
            'detection_rate_variation': {
                'mean': float(np.mean(detection_rates)),
                'std': float(np.std(detection_rates)),
                'trend': self._analyze_trend(detection_rates)
            },
            'periodic_effects': self._analyze_periodicity(detection_rates)
        }
    
    def _determine_overall_impact(self, baseline: Dict[str, Any], wind_farm: Dict[str, Any]) -> str:
        """确定总体影响等级"""
        pd_impact = self._assess_detection_impact(baseline, wind_farm)
        far_impact = self._assess_false_alarm_impact(baseline, wind_farm)
        
        # 综合评估
        if (pd_impact['impact_level'] == 'severe' or 
            far_impact['impact_level'] == 'severe'):
            return 'severe'
        elif (pd_impact['impact_level'] == 'significant' or 
              far_impact['impact_level'] == 'significant'):
            return 'significant'
        elif (pd_impact['impact_level'] == 'moderate' or 
              far_impact['impact_level'] == 'moderate'):
            return 'moderate'
        else:
            return 'negligible'
    
    def _classify_impact_level(self, value: float, levels: Dict[str, Any], metric: str) -> str:
        """分类影响等级"""
        for level_name, level_range in levels.items():
            min_val, max_val = level_range[metric]
            if min_val <= value < max_val:
                return level_name
        return 'negligible'
    
    def generate_quantitative_report(self) -> Dict[str, Any]:
        """生成量化评估报告"""
        return {
            'executive_summary': self._generate_executive_summary(),
            'methodology': self._describe_methodology(),
            'quantitative_results': self._compile_quantitative_results(),
            'recommendations': self._generate_recommendations(),
            'uncertainty_analysis': self._analyze_uncertainties()
        }
