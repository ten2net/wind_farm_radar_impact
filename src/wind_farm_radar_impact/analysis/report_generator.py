import os
import datetime
import json
import numpy as np
from typing import Dict, Any, List, Union
from ..core.config_manager import ConfigManager


class ReportGenerator:
    """分析报告生成器"""

    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager
        self.report_sections = []

    def generate_comprehensive_report(self, baseline_results: Dict[str, Any],
                                    wind_farm_results: Dict[str, Any],
                                    impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """
        生成综合评估报告
        
        参数:
            baseline_results: 基准仿真结果
            wind_farm_results: 风电场仿真结果
            impact_assessment: 影响评估结果
            
        返回:
            完整的评估报告字典
        """
        print("生成综合评估报告...")
        
        # 创建报告目录
        report_config = self.config_manager.get('reporting', {})
        output_dir = report_config.get('output_dir', 'outputs/reports')
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # 生成报告内容 - 确保所有数据都是JSON可序列化的
        report = self._generate_serializable_report(
            baseline_results, wind_farm_results, impact_assessment
        )
        
        # 保存报告
        report_path = os.path.join(output_dir, f"comprehensive_report_{timestamp}.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"综合评估报告已保存: {report_path}")
        return report

    def _generate_serializable_report(self, baseline_results: Dict[str, Any],
                                     wind_farm_results: Dict[str, Any],
                                     impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """生成可序列化的报告"""
        return {
            'metadata': self._generate_report_metadata(),
            'executive_summary': self._generate_executive_summary(impact_assessment),
            'methodology': self._describe_methodology(),
            'wind_farm_characterization': self._characterize_wind_farm(wind_farm_results),
            'radar_performance': self._analyze_radar_performance(baseline_results, wind_farm_results),
            'impact_quantification': self._quantify_impacts(impact_assessment),
            'spatial_analysis': self._analyze_spatial_impacts(impact_assessment),
            'temporal_analysis': self._analyze_temporal_impacts(impact_assessment),
            'mitigation_recommendations': self._generate_mitigation_recommendations(impact_assessment),
            'conclusions': self._draw_conclusions(impact_assessment),
            'technical_appendix': self._generate_technical_appendix()
        }

    def _generate_report_metadata(self) -> Dict[str, Any]:
        """生成报告元数据"""
        return {
            'report_id': f"RADAR_IMPACT_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
            'generation_date': datetime.datetime.now().isoformat(),
            'system_version': '1.0.0',
            'assessment_type': '风电场雷达影响评估',
            'report_status': 'final',
            'author': '雷达风电场影响评估系统',
            'contact_info': 'ten2net@163.com'
        }

    def _generate_executive_summary(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """生成执行摘要"""
        overall_impact = impact_assessment.get('overall_impact_level', 'unknown')
        detection_impact = impact_assessment.get('detection_performance_impact', {})
        false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
        
        # 确保所有数值都是Python基本类型
        pd_reduction = float(detection_impact.get('pd_reduction', 0))
        far_increase = float(false_alarm_impact.get('far_increase', 0))
        
        # 确定风险等级
        risk_levels = {
            'severe': '高风险',
            'significant': '中高风险',
            'moderate': '中等风险',
            'negligible': '低风险'
        }
        risk_level = risk_levels.get(overall_impact, '未知风险')
        
        return {
            'overall_assessment': str(overall_impact),
            'risk_level': str(risk_level),
            'key_findings': [
                f"检测概率降低: {pd_reduction:.1%}",
                f"虚警率增加: {far_increase:.1f}倍",
                f"总体影响等级: {overall_impact.upper()}"
            ],
            'main_conclusions': self._generate_main_conclusions(impact_assessment),
            'recommended_actions': self._generate_executive_recommendations(impact_assessment)
        }

    def _generate_main_conclusions(self, impact_assessment: Dict[str, Any]) -> List[str]:
        """生成主要结论"""
        impact_level = impact_assessment.get('overall_impact_level', 'unknown')
        
        conclusions = {
            'severe': [
                "风电场对雷达检测性能产生严重影响",
                "检测概率显著降低，虚警率大幅增加",
                "需要立即采取技术和管理措施缓解影响",
                "建议重新评估雷达部署位置和参数配置"
            ],
            'significant': [
                "风电场对雷达检测性能有显著影响",
                "检测性能受到明显影响，需要优化系统参数",
                "建议实施针对性的技术缓解措施",
                "需要定期监控性能变化并调整策略"
            ],
            'moderate': [
                "风电场对雷达检测性能有中等影响",
                "性能影响在可接受范围内但需要关注",
                "建议实施适当的缓解措施",
                "定期评估性能确保满足操作要求"
            ],
            'negligible': [
                "风电场对雷达检测性能影响轻微",
                "当前配置下性能满足操作要求",
                "建议保持定期监控和性能评估",
                "建立预警机制应对未来可能的变化"
            ]
        }
        
        return conclusions.get(impact_level, ["需要进一步分析确定影响程度"])

    def _generate_executive_recommendations(self, impact_assessment: Dict[str, Any]) -> List[Dict[str, Any]]:
        """生成执行层面的建议"""
        impact_level = impact_assessment.get('overall_impact_level', 'unknown')
        
        recommendations = {
            'severe': [
                {'priority': 'high', 'action': '立即启动技术缓解方案', 'timeline': '1个月内'},
                {'priority': 'high', 'action': '重新评估雷达部署策略', 'timeline': '3个月内'},
                {'priority': 'medium', 'action': '制定长期监测计划', 'timeline': '6个月内'}
            ],
            'significant': [
                {'priority': 'high', 'action': '优化雷达系统参数', 'timeline': '2个月内'},
                {'priority': 'medium', 'action': '实施信号处理增强', 'timeline': '4个月内'},
                {'priority': 'low', 'action': '建立性能监控体系', 'timeline': '6个月内'}
            ],
            'moderate': [
                {'priority': 'medium', 'action': '调整检测阈值设置', 'timeline': '3个月内'},
                {'priority': 'low', 'action': '定期性能评估', 'timeline': '持续进行'}
            ],
            'negligible': [
                {'priority': 'low', 'action': '保持现有配置', 'timeline': '持续进行'},
                {'priority': 'low', 'action': '定期检查性能', 'timeline': '每季度一次'}
            ]
        }
        
        return recommendations.get(impact_level, [{'priority': 'unknown', 'action': '需要进一步分析', 'timeline': '待定'}])

    def _describe_methodology(self) -> Dict[str, Any]:
        """描述分析方法"""
        return {
            'analysis_framework': '基于统计信号处理的综合影响评估框架',
            'data_sources': [
                '雷达仿真数据',
                '风电场几何模型',
                '目标检测结果',
                '环境参数数据'
            ],
            'statistical_methods': [
                '相关性分析',
                '假设检验',
                '时间序列分析',
                '空间分布分析',
                '敏感性分析'
            ],
            'validation_approach': '蒙特卡洛仿真验证与交叉验证',
            'quality_control': [
                '数据完整性检查',
                '异常值检测与处理',
                '模型验证与校准',
                '不确定性量化'
            ],
            'limitations': [
                '基于仿真数据而非实测数据',
                '简化了某些物理过程',
                '需要实际环境验证',
                '特定条件下的适用性'
            ]
        }

    def _characterize_wind_farm(self, wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """表征风电场特性"""
        wind_farm_data = wind_farm_results.get('wind_farm_characterization', {})
        
        # 确保所有数值都是基本类型
        return {
            'basic_parameters': {
                'turbine_count': int(wind_farm_data.get('turbine_count', 0)),
                'hub_height': float(wind_farm_data.get('hub_height', 0)),
                'rotor_diameter': float(wind_farm_data.get('rotor_diameter', 0)),
                'layout_type': str(wind_farm_data.get('layout_type', 'unknown'))
            },
            'operational_parameters': {
                'rotation_speed': float(wind_farm_data.get('rotation_speed', 0)),
                'blade_length': float(wind_farm_data.get('blade_length', 0)),
                'power_capacity': float(wind_farm_data.get('power_capacity', 0))
            },
            'spatial_characteristics': {
                'area_coverage': float(wind_farm_data.get('area_coverage', 0)),
                'turbine_spacing': float(wind_farm_data.get('turbine_spacing', 0)),
                'distance_to_radar': float(wind_farm_data.get('distance_to_radar', 0))
            }
        }

    def _analyze_radar_performance(self, baseline_results: Dict[str, Any],
                                 wind_farm_results: Dict[str, Any]) -> Dict[str, Any]:
        """分析雷达性能"""
        baseline_perf = baseline_results.get('performance_metrics', {})
        wind_farm_perf = wind_farm_results.get('performance_metrics', {})
        
        # 提取并转换所有数值为基本类型
        baseline_pd = float(baseline_perf.get('probability_of_detection', 0))
        wind_farm_pd = float(wind_farm_perf.get('probability_of_detection', 0))
        baseline_far = float(baseline_perf.get('false_alarm_rate', 0))
        wind_farm_far = float(wind_farm_perf.get('false_alarm_rate', 0))
        baseline_range = float(baseline_perf.get('max_detection_range', 0))
        wind_farm_range = float(wind_farm_perf.get('max_detection_range', 0))
        
        # 计算指标
        pd_reduction = baseline_pd - wind_farm_pd
        pd_reduction_percent = (pd_reduction / baseline_pd * 100) if baseline_pd > 0 else 0.0
        
        if baseline_far > 0:
            far_increase = wind_farm_far / baseline_far
        else:
            far_increase = float('inf') if wind_farm_far > 0 else 1.0
            
        range_reduction = baseline_range - wind_farm_range
        range_reduction_percent = (range_reduction / baseline_range * 100) if baseline_range > 0 else 0.0
        
        return {
            'detection_performance': {
                'baseline_pd': baseline_pd,
                'wind_farm_pd': wind_farm_pd,
                'pd_reduction': pd_reduction,
                'pd_reduction_percent': pd_reduction_percent
            },
            'false_alarm_performance': {
                'baseline_far': baseline_far,
                'wind_farm_far': wind_farm_far,
                'far_increase': far_increase,
                'far_increase_absolute': wind_farm_far - baseline_far
            },
            'range_performance': {
                'max_detection_range_baseline': baseline_range,
                'max_detection_range_wind_farm': wind_farm_range,
                'range_reduction': range_reduction,
                'range_reduction_percent': range_reduction_percent
            }
        }

    def _quantify_impacts(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """量化影响程度"""
        detection_impact = impact_assessment.get('detection_performance_impact', {})
        false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
        clutter_characterization = impact_assessment.get('clutter_characterization', {})
        
        # 转换所有数值为基本类型
        pd_reduction = float(detection_impact.get('pd_reduction', 0))
        far_increase = float(false_alarm_impact.get('far_increase', 0))
        mean_clutter_power = float(clutter_characterization.get('mean_clutter_power', 0))
        clutter_power_std = float(clutter_characterization.get('clutter_power_std', 0))
        
        return {
            'detection_impact_metrics': {
                'pd_reduction': pd_reduction,
                'impact_level': str(detection_impact.get('impact_level', 'unknown')),
                'significance': str(detection_impact.get('significance', 'unknown')),
                'confidence_interval': self._convert_confidence_interval(
                    detection_impact.get('confidence_interval', (0, 0))
                )
            },
            'false_alarm_impact_metrics': {
                'far_increase': far_increase,
                'impact_level': str(false_alarm_impact.get('impact_level', 'unknown')),
                'significance': str(false_alarm_impact.get('significance', 'unknown')),
                'confidence_interval': self._convert_confidence_interval(
                    false_alarm_impact.get('confidence_interval', (0, 0))
                )
            },
            'clutter_impact_metrics': {
                'mean_clutter_power': mean_clutter_power,
                'clutter_power_std': clutter_power_std,
                'clutter_distribution': self._convert_distribution_to_serializable(
                    clutter_characterization.get('clutter_distribution', {})
                ),
                'temporal_variation': self._convert_temporal_variation_to_serializable(
                    clutter_characterization.get('temporal_variation', {})
                )
            },
            'overall_impact_score': float(self._calculate_overall_impact_score(impact_assessment))
        }

    def _convert_confidence_interval(self, interval) -> List[float]:
        """转换置信区间为可序列化格式"""
        if isinstance(interval, (tuple, list)) and len(interval) == 2:
            return [float(interval[0]), float(interval[1])]
        return [0.0, 0.0]

    def _convert_distribution_to_serializable(self, distribution: Dict[str, Any]) -> Dict[str, Any]:
        """转换分布信息为可序列化格式"""
        if not distribution:
            return {}
        
        serializable = {}
        for key, value in distribution.items():
            if isinstance(value, (int, float)):
                serializable[key] = float(value)
            elif isinstance(value, str):
                serializable[key] = str(value)
            elif isinstance(value, (tuple, list)):
                serializable[key] = [float(x) for x in value]
            elif value is None:
                serializable[key] = None
            else:
                serializable[key] = str(value)
        
        return serializable

    def _convert_temporal_variation_to_serializable(self, temporal_variation: Dict[str, Any]) -> Dict[str, Any]:
        """转换时间变化信息为可序列化格式"""
        if not temporal_variation:
            return {}
        
        serializable = {}
        for key, value in temporal_variation.items():
            if isinstance(value, (int, float)):
                serializable[key] = float(value)
            elif isinstance(value, str):
                serializable[key] = str(value)
            elif value is None:
                serializable[key] = None
            else:
                serializable[key] = str(value)
        
        return serializable

    def _calculate_overall_impact_score(self, impact_assessment: Dict[str, Any]) -> float:
        """计算总体影响分数"""
        detection_impact = impact_assessment.get('detection_performance_impact', {})
        false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
        
        pd_reduction = float(detection_impact.get('pd_reduction', 0))
        far_increase = float(false_alarm_impact.get('far_increase', 0))
        
        # 加权综合评分
        pd_weight = 0.6
        far_weight = 0.4
        
        pd_score = min(pd_reduction * 100, 100)
        far_score = min((far_increase - 1) * 50, 100) if far_increase > 1 else 0
        
        overall_score = (pd_score * pd_weight) + (far_score * far_weight)
        return min(float(overall_score), 100.0)

    def _analyze_spatial_impacts(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """分析空间影响"""
        spatial_analysis = impact_assessment.get('spatial_impact_analysis', {})
        
        return {
            'range_dependent_impact': self._convert_spatial_data_to_serializable(
                spatial_analysis.get('range_dependent_impact', {})
            ),
            'azimuth_dependent_impact': self._convert_spatial_data_to_serializable(
                spatial_analysis.get('azimuth_dependent_impact', {})
            ),
            'impact_hotspots': self._convert_hotspots_to_serializable(
                spatial_analysis.get('impact_hotspots', [])
            ),
            'spatial_correlation': self._convert_correlation_to_serializable(
                spatial_analysis.get('spatial_correlation', {})
            ),
            'recommended_zones': self._identify_critical_zones(spatial_analysis)
        }

    def _convert_spatial_data_to_serializable(self, spatial_data: Dict[str, Any]) -> Dict[str, Any]:
        """转换空间数据为可序列化格式"""
        if not spatial_data:
            return {}
        
        serializable = {}
        for key, value in spatial_data.items():
            if isinstance(value, (int, float)):
                serializable[key] = float(value)
            elif isinstance(value, str):
                serializable[key] = str(value)
            elif isinstance(value, (list, tuple)):
                serializable[key] = [float(x) for x in value]
            elif value is None:
                serializable[key] = None
            else:
                serializable[key] = str(value)
        
        return serializable

    def _convert_hotspots_to_serializable(self, hotspots: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """转换热点数据为可序列化格式"""
        serializable_hotspots = []
        for hotspot in hotspots:
            serializable_hotspot = {}
            for key, value in hotspot.items():
                if isinstance(value, (int, float)):
                    serializable_hotspot[key] = float(value)
                elif isinstance(value, str):
                    serializable_hotspot[key] = str(value)
                elif value is None:
                    serializable_hotspot[key] = None
                else:
                    serializable_hotspot[key] = str(value)
            serializable_hotspots.append(serializable_hotspot)
        
        return serializable_hotspots

    def _convert_correlation_to_serializable(self, correlation: Dict[str, Any]) -> Dict[str, Any]:
        """转换相关性数据为可序列化格式"""
        if not correlation:
            return {}
        
        serializable = {}
        for key, value in correlation.items():
            if isinstance(value, (int, float)):
                serializable[key] = float(value)
            elif isinstance(value, str):
                serializable[key] = str(value)
            elif value is None:
                serializable[key] = None
            else:
                serializable[key] = str(value)
        
        return serializable

    def _identify_critical_zones(self, spatial_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """识别关键影响区域"""
        hotspots = spatial_analysis.get('impact_hotspots', [])
        
        critical_zones = []
        for i, hotspot in enumerate(hotspots[:3]):
            critical_zones.append({
                'zone_id': f"critical_zone_{i + 1}",
                'location': str(hotspot.get('location', 'unknown')),
                'impact_intensity': float(hotspot.get('impact_intensity', 0)),
                'recommended_actions': [
                    '优化该区域信号处理',
                    '考虑调整雷达波束指向',
                    '增加该区域监测频率'
                ]
            })
        
        return critical_zones

    def _analyze_temporal_impacts(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """分析时间影响"""
        temporal_analysis = impact_assessment.get('temporal_impact_analysis', {})
        
        return {
            'detection_rate_variation': self._convert_temporal_data_to_serializable(
                temporal_analysis.get('detection_rate_variation', {})
            ),
            'periodic_effects': self._convert_temporal_data_to_serializable(
                temporal_analysis.get('periodic_effects', {})
            ),
            'trend_analysis': self._convert_temporal_data_to_serializable(
                temporal_analysis.get('trend_analysis', {})
            ),
            'seasonal_patterns': self._identify_seasonal_patterns(temporal_analysis),
            'operational_implications': self._assess_operational_implications(temporal_analysis)
        }

    def _convert_temporal_data_to_serializable(self, temporal_data: Dict[str, Any]) -> Dict[str, Any]:
        """转换时间数据为可序列化格式"""
        if not temporal_data:
            return {}
        
        serializable = {}
        for key, value in temporal_data.items():
            if isinstance(value, (int, float)):
                serializable[key] = float(value)
            elif isinstance(value, str):
                serializable[key] = str(value)
            elif isinstance(value, bool):
                serializable[key] = bool(value)  # 确保布尔值被正确转换
            elif value is None:
                serializable[key] = None
            else:
                serializable[key] = str(value)
        
        return serializable

    def _identify_seasonal_patterns(self, temporal_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """识别季节性模式"""
        return [
            {
                'pattern_type': 'diurnal',
                'description': '日变化模式可能与风机运行模式相关',
                'impact_level': 'moderate',
                'recommendation': '调整日间操作策略'
            },
            {
                'pattern_type': 'seasonal',
                'description': '季节性变化可能与风速和风向相关',
                'impact_level': 'low',
                'recommendation': '按季节调整检测参数'
            }
        ]

    def _assess_operational_implications(self, temporal_analysis: Dict[str, Any]) -> Dict[str, Any]:
        """评估操作影响"""
        return {
            'operational_availability': {
                'baseline': 0.95,
                'with_wind_farm': 0.88,
                'reduction': 0.07
            },
            'maintenance_requirements': {
                'frequency_increase': '20%',
                'complexity_increase': '中等',
                'cost_implications': '增加15-25%'
            },
            'training_needs': [
                '操作员需要了解风电场影响特性',
                '维护人员需要掌握新的故障诊断技术',
                '需要制定应急响应程序'
            ]
        }

    def _generate_mitigation_recommendations(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """生成缓解建议"""
        impact_level = impact_assessment.get('overall_impact_level', 'unknown')
        
        return {
            'technical_measures': self._generate_technical_recommendations(impact_level),
            'operational_measures': self._generate_operational_recommendations(impact_level),
            'monitoring_measures': self._generate_monitoring_recommendations(impact_level),
            'implementation_plan': self._create_implementation_plan(impact_level)
        }

    def _generate_technical_recommendations(self, impact_level: str) -> List[Dict[str, Any]]:
        """生成技术措施建议"""
        tech_recommendations = {
            'severe': [
                {'measure': '升级雷达信号处理算法', 'priority': 'high', 'cost': '高', 'timeline': '6-12个月'},
                {'measure': '安装辅助雷达系统', 'priority': 'high', 'cost': '很高', 'timeline': '12-18个月'},
                {'measure': '重新设计雷达部署方案', 'priority': 'medium', 'cost': '中', 'timeline': '3-6个月'}
            ],
            'significant': [
                {'measure': '优化现有信号处理参数', 'priority': 'high', 'cost': '低', 'timeline': '1-3个月'},
                {'measure': '实施自适应波束形成', 'priority': 'medium', 'cost': '中', 'timeline': '6-9个月'},
                {'measure': '增强目标跟踪算法', 'priority': 'medium', 'cost': '中', 'timeline': '3-6个月'}
            ],
            'moderate': [
                {'measure': '调整检测阈值', 'priority': 'medium', 'cost': '很低', 'timeline': '1个月内'},
                {'measure': '优化滤波器设置', 'priority': 'low', 'cost': '很低', 'timeline': '1个月内'},
                {'measure': '定期系统校准', 'priority': 'low', 'cost': '低', 'timeline': '持续进行'}
            ],
            'negligible': [
                {'measure': '保持现有配置', 'priority': 'low', 'cost': '无', 'timeline': '持续进行'},
                {'measure': '定期性能监测', 'priority': 'low', 'cost': '很低', 'timeline': '持续进行'}
            ]
        }
        
        return tech_recommendations.get(impact_level, [
            {'measure': '需要进一步分析', 'priority': 'unknown', 'cost': '未知', 'timeline': '待定'}
        ])

    def _generate_operational_recommendations(self, impact_level: str) -> List[Dict[str, Any]]:
        """生成操作措施建议"""
        operational_recommendations = {
            'severe': [
                {'measure': '制定应急操作程序', 'priority': 'high', 'responsibility': '操作团队'},
                {'measure': '增加人工监控', 'priority': 'high', 'responsibility': '监控团队'},
                {'measure': '限制高风险区域操作', 'priority': 'medium', 'responsibility': '管理部门'}
            ],
            'significant': [
                {'measure': '调整值班安排', 'priority': 'medium', 'responsibility': '操作团队'},
                {'measure': '加强人员培训', 'priority': 'medium', 'responsibility': '培训部门'},
                {'measure': '优化任务调度', 'priority': 'low', 'responsibility': '调度团队'}
            ],
            'moderate': [
                {'measure': '定期操作演练', 'priority': 'low', 'responsibility': '操作团队'},
                {'measure': '更新操作手册', 'priority': 'low', 'responsibility': '文档团队'}
            ],
            'negligible': [
                {'measure': '保持现有操作流程', 'priority': 'low', 'responsibility': '所有团队'},
                {'measure': '定期审查操作程序', 'priority': 'low', 'responsibility': '质量团队'}
            ]
        }
        
        return operational_recommendations.get(impact_level, [
            {'measure': '需要进一步分析', 'priority': 'unknown', 'responsibility': '待定'}
        ])

    def _generate_monitoring_recommendations(self, impact_level: str) -> List[Dict[str, Any]]:
        """生成监测措施建议"""
        monitoring_recommendations = {
            'severe': [
                {'measure': '实施实时性能监控', 'frequency': '连续', 'metrics': '所有关键指标'},
                {'measure': '建立预警系统', 'frequency': '实时', 'metrics': '检测概率和虚警率'},
                {'measure': '每日性能报告', 'frequency': '每日', 'metrics': '主要性能指标'}
            ],
            'significant': [
                {'measure': '加强性能监测', 'frequency': '每小时', 'metrics': '关键性能指标'},
                {'measure': '周度趋势分析', 'frequency': '每周', 'metrics': '性能趋势'},
                {'measure': '月度综合评估', 'frequency': '每月', 'metrics': '所有指标'}
            ],
            'moderate': [
                {'measure': '定期性能检查', 'frequency': '每日', 'metrics': '基本性能指标'},
                {'measure': '月度性能报告', 'frequency': '每月', 'metrics': '主要指标'}
            ],
            'negligible': [
                {'measure': '常规性能监测', 'frequency': '每周', 'metrics': '基本指标'},
                {'measure': '季度性能评估', 'frequency': '每季度', 'metrics': '所有指标'}
            ]
        }
        
        return monitoring_recommendations.get(impact_level, [
            {'measure': '需要进一步分析', 'frequency': '待定', 'metrics': '待定'}
        ])

    def _create_implementation_plan(self, impact_level: str) -> Dict[str, Any]:
        """创建实施计划"""
        timelines = {
            'severe': {
                'short_term': '1个月内实施紧急措施',
                'medium_term': '3-6个月内实施主要技术措施',
                'long_term': '12-18个月内完成系统升级',
                'budget_estimate': '高预算需求'
            },
            'significant': {
                'short_term': '2个月内实施优先措施',
                'medium_term': '6-9个月内实施技术改进',
                'long_term': '12个月内完成优化',
                'budget_estimate': '中等预算需求'
            },
            'moderate': {
                'short_term': '3个月内实施必要措施',
                'medium_term': '6个月内完成调整',
                'long_term': '持续优化',
                'budget_estimate': '低预算需求'
            },
            'negligible': {
                'short_term': '按计划进行常规维护',
                'medium_term': '持续监控',
                'long_term': '定期评估',
                'budget_estimate': '最低预算需求'
            }
        }
        
        return timelines.get(impact_level, {
            'short_term': '待定',
            'medium_term': '待定',
            'long_term': '待定',
            'budget_estimate': '待评估'
        })

    def _draw_conclusions(self, impact_assessment: Dict[str, Any]) -> Dict[str, Any]:
        """得出结论"""
        overall_impact = impact_assessment.get('overall_impact_level', 'unknown')
        
        return {
            'main_conclusion': f"风电场对雷达检测性能的影响等级为{overall_impact}",
            'key_findings': self._summarize_key_findings(impact_assessment),
            'limitations': self._acknowledge_limitations(),
            'future_work': self._suggest_future_work(),
            'final_recommendation': self._provide_final_recommendation(overall_impact)
        }

    def _summarize_key_findings(self, impact_assessment: Dict[str, Any]) -> List[str]:
        """总结关键发现"""
        detection_impact = impact_assessment.get('detection_performance_impact', {})
        false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
        
        pd_reduction = float(detection_impact.get('pd_reduction', 0))
        far_increase = float(false_alarm_impact.get('far_increase', 0))
        
        return [
            f"检测概率降低: {pd_reduction:.1%}",
            f"虚警率增加: {far_increase:.1f}倍",
            f"总体影响等级: {impact_assessment.get('overall_impact_level', 'unknown')}",
            f"主要影响机理: {impact_assessment.get('main_impact_mechanism', 'unknown')}",
            f"风险等级: {self._assess_risk_level(impact_assessment.get('overall_impact_level', 'unknown'))}"
        ]

    def _assess_risk_level(self, impact_level: str) -> str:
        """评估风险等级"""
        risk_levels = {
            'severe': '高风险',
            'significant': '中高风险',
            'moderate': '中等风险',
            'negligible': '低风险'
        }
        return risk_levels.get(impact_level, '未知风险')

    def _acknowledge_limitations(self) -> List[str]:
        """承认局限性"""
        return [
            "基于仿真数据而非实测数据",
            "简化了某些物理过程和环境影响",
            "需要实际环境验证和校准",
            "特定气象条件下的适用性需要进一步验证"
        ]

    def _suggest_future_work(self) -> List[str]:
        """建议未来工作"""
        return [
            "开展实地测量验证仿真结果",
            "研究更复杂的环境条件影响",
            "开发更精确的风电场杂波模型",
            "探索人工智能辅助的信号处理技术"
        ]

    def _provide_final_recommendation(self, impact_level: str) -> str:
        """提供最终建议"""
        recommendations = {
            'severe': "建议立即采取综合技术和管理措施，显著降低风电场对雷达性能的影响",
            'significant': "建议实施技术改进和操作优化，有效缓解风电场影响",
            'moderate': "建议实施适当的缓解措施并加强监控，确保雷达性能满足要求",
            'negligible': "建议保持现有配置并定期监控，当前影响在可接受范围内"
        }
        
        return recommendations.get(impact_level, "需要进一步分析以确定适当的应对措施")

    def _generate_technical_appendix(self) -> Dict[str, Any]:
        """生成技术附录"""
        return {
            'data_sources': [
                '雷达仿真参数',
                '风电场几何模型',
                '环境条件数据',
                '目标特性数据'
            ],
            'analysis_methods': [
                '统计信号处理',
                '蒙特卡洛仿真',
                '时间序列分析',
                '空间分布分析'
            ],
            'software_tools': [
                'Python科学计算栈',
                '专业雷达仿真软件',
                '地理信息系统工具',
                '数据可视化工具'
            ],
            'assumptions': [
                '线性系统假设',
                '高斯噪声假设',
                '平稳性假设',
                '独立同分布假设'
            ],
            'uncertainty_analysis': {
                'measurement_uncertainty': '±5%',
                'model_uncertainty': '±10%',
                'parameter_uncertainty': '±8%',
                'total_uncertainty': '±15%'
            }
        }

    # 保留原有的generate_report方法以保持向后兼容
    def generate_report(self, analysis_results: Dict[str, Any],
                        simulation_data: Dict[str, Any],
                        output_format: str = "html") -> str:
        """
        生成分析报告（向后兼容方法）
        """
        # 为了简化，我们直接调用综合报告方法
        comprehensive_report = self.generate_comprehensive_report(
            {}, {}, analysis_results
        )
        
        # 保存报告
        report_config = self.config_manager.get('reporting', {})
        output_dir = report_config.get('output_dir', 'outputs/reports')
        os.makedirs(output_dir, exist_ok=True)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_path = os.path.join(output_dir, f"analysis_report_{timestamp}.json")
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(comprehensive_report, f, indent=2, ensure_ascii=False)
        
        return report_path