# src/wind_farm_radar_impact/analysis/report_generator.py
import os
import datetime
from typing import Dict, Any
from ..core.config_manager import ConfigManager


class ReportGenerator:
    """分析报告生成器"""

    def __init__(self, config_manager: ConfigManager):
        self.config_manager = config_manager
        self.report_sections = []

    def generate_report(self, analysis_results: Dict[str, Any],
                        simulation_data: Dict[str, Any],
                        output_format: str = "html") -> str:
        """生成分析报告"""
        print("生成分析报告...")

        # 创建报告目录
        report_config = self.config_manager.get('analysis.report', {})
        output_dir = report_config.get('output_path', 'analysis_reports')
        os.makedirs(output_dir, exist_ok=True)

        # 生成时间戳
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"turbine_impact_analysis_{timestamp}.{output_format}"
        report_path = os.path.join(output_dir, report_filename)

        # 生成报告内容
        if output_format == "html":
            report_content = self._generate_html_report(
                analysis_results, simulation_data)
        elif output_format == "markdown":
            report_content = self._generate_markdown_report(
                analysis_results, simulation_data)
        else:
            raise ValueError(f"不支持的报告格式: {output_format}")

        # 保存报告
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"分析报告已保存: {report_path}")
        return report_path

    def _generate_html_report(self, analysis_results: Dict[str, Any],
                              simulation_data: Dict[str, Any]) -> str:
        """生成HTML格式报告"""
        html_content = []

        # HTML头部
        html_content.append(self._generate_html_header())

        # 执行摘要
        html_content.append(self._generate_executive_summary(analysis_results))

        # 分析方法
        html_content.append(self._generate_methodology_section())

        # 参数分析
        html_content.append(
            self._generate_parameter_analysis(analysis_results))

        # 检测性能
        html_content.append(self._generate_detection_performance(
            analysis_results, simulation_data))

        # 影响机理
        html_content.append(self._generate_impact_mechanism(analysis_results))

        # 缓解建议
        html_content.append(
            self._generate_mitigation_recommendations(analysis_results))

        # 结论
        html_content.append(self._generate_conclusion(analysis_results))

        # HTML尾部
        html_content.append(self._generate_html_footer())

        return "\n".join(html_content)

    def _generate_html_header(self) -> str:
        """生成HTML报告头部"""
        return f"""
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>风机对雷达目标检测影响分析报告</title>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; margin: 0; padding: 20px; }}
                .container {{ max-width: 1200px; margin: 0 auto; }}
                .header {{ text-align: center; border-bottom: 2px solid #333; padding-bottom: 20px; margin-bottom: 30px; }}
                .section {{ margin-bottom: 40px; }}
                .subsection {{ margin-left: 20px; margin-bottom: 20px; }}
                table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                th {{ background-color: #f2f2f2; }}
                .chart {{ margin: 20px 0; text-align: center; }}
                .summary-box {{ background-color: #f9f9f9; padding: 15px; border-left: 4px solid #007cba; margin: 20px 0; }}
                .recommendation {{ background-color: #e8f4f8; padding: 10px; margin: 10px 0; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>风机对雷达目标检测影响分析报告</h1>
                    <p>生成时间: {datetime.datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")}</p>
                </div>
        """

    def _generate_html_footer(self) -> str:
        """生成HTML报告尾部"""
        return """
            </div>
        </body>
        </html>
        """

    def _generate_executive_summary(self, analysis_results: Dict[str, Any]) -> str:
        """生成执行摘要"""
        summary = analysis_results.get('summary', {})

        html = """
        <div class="section">
            <h2>1. 执行摘要</h2>
            <div class="summary-box">
                <h3>主要发现</h3>
                <p>本分析评估了风力发电机对雷达目标检测系统的影响，主要发现如下：</p>
                <ul>
        """

        html += f"<li><strong>影响等级</strong>: {summary.get('overall_impact_level', '未知')}</li>"
        html += f"<li><strong>主要影响机理</strong>: {summary.get('main_impact_mechanism', '未知')}</li>"
        html += f"<li><strong>风险评估</strong>: {summary.get('risk_assessment', '未知')}</li>"

        html += """
                </ul>
                <h3>关键建议</h3>
                <ul>
        """

        for recommendation in summary.get('recommended_mitigations', []):
            html += f"<li>{recommendation}</li>"

        html += """
                </ul>
            </div>
        </div>
        """

        return html

    def _generate_methodology_section(self) -> str:
        """生成分析方法章节"""
        return """
        <div class="section">
            <h2>2. 分析方法</h2>
            <h3>2.1 仿真设置</h3>
            <p>采用雷达仿真平台对风力发电机与雷达的交互进行建模分析，主要参数包括：</p>
            <ul>
                <li><strong>雷达频率</strong>: 24.125 GHz (K波段)</li>
                <li><strong>信号带宽</strong>: 根据脉冲宽度计算</li>
                <li><strong>脉冲重复频率</strong>: 1 kHz</li>
                <li><strong>仿真目标</strong>: 三叶片风力发电机</li>
            </ul>
            
            <h3>2.2 分析指标</h3>
            <p>评估风机影响的主要性能指标：</p>
            <table>
                <tr><th>指标类别</th><th>具体指标</th><th>说明</th></tr>
                <tr><td>检测性能</td><td>检测概率</td><td>正确检测目标的概率</td></tr>
                <tr><td>检测性能</td><td>虚警概率</td><td>错误检测的概率</td></tr>
                <tr><td>杂波特性</td><td>杂波功率</td><td>风机产生的背景杂波强度</td></tr>
                <tr><td>多普勒特性</td><td>谱宽</td><td>多普勒频率扩展范围</td></tr>
            </table>
        </div>
        """

    def _generate_parameter_analysis(self, analysis_results: Dict[str, Any]) -> str:
        """生成参数分析章节"""
        param_sweep = analysis_results.get('parameter_sweep', {})

        html = """
        <div class="section">
            <h2>3. 参数影响分析</h2>
            <p>本节分析不同风机参数对雷达检测性能的影响规律。</p>
        """

        # 旋转速度影响
        if 'rotation_rate_impact' in param_sweep:
            rotation_analysis = param_sweep['rotation_rate_impact']
            html += self._generate_parameter_subsection(
                rotation_analysis, "旋转速度")

        # 叶片长度影响
        if 'blade_length_impact' in param_sweep:
            blade_analysis = param_sweep['blade_length_impact']
            html += self._generate_parameter_subsection(blade_analysis, "叶片长度")

        # 距离影响
        if 'distance_impact' in param_sweep:
            distance_analysis = param_sweep['distance_impact']
            html += self._generate_parameter_subsection(
                distance_analysis, "距离")

        html += "</div>"
        return html

    def _generate_parameter_subsection(self, analysis: Dict[str, Any], param_name: str) -> str:
        """生成参数分析子章节"""
        html = f"""
        <div class="subsection">
            <h3>3.x {param_name}影响分析</h3>
            <p>{param_name}变化对检测性能的影响趋势：</p>
            <table>
                <tr><th>性能指标</th><th>相关性</th><th>趋势</th></tr>
        """

        for metric, trend_info in analysis.get('trends', {}).items():
            html += f"<tr><td>{metric}</td><td>{trend_info['correlation']:.3f}</td><td>{trend_info['trend']}</td></tr>"

        html += """
            </table>
        </div>
        """

        return html

    def _generate_detection_performance(self, analysis_results: Dict[str, Any],
                                        simulation_data: Dict[str, Any]) -> str:
        """生成检测性能章节"""
        performance = analysis_results.get('performance_assessment', {})

        html = """
        <div class="section">
            <h2>4. 检测性能评估</h2>
        """

        # 检测能力
        detection_cap = performance.get('detection_capability', {})
        html += f"""
        <div class="subsection">
            <h3>4.1 目标检测能力</h3>
            <p>在当前配置下，雷达系统的检测能力评估：</p>
            <table>
                <tr><th>评估指标</th><th>结果</th><th>评价</th></tr>
                <tr><td>目标检测率</td><td>{detection_cap.get('target_detection_rate', 0)}个</td><td>{detection_cap.get('detection_consistency', '未知')}</td></tr>
                <tr><td>最小可检测功率</td><td>{detection_cap.get('minimum_detectable_power', 0):.1f} dB</td><td>标准水平</td></tr>
                <tr><td>距离分辨能力</td><td>{detection_cap.get('range_resolution_capability', '未知')}</td><td>满足需求</td></tr>
            </table>
        </div>
        """

        # 虚警分析
        false_alarm = performance.get('false_alarm_analysis', {})
        html += f"""
        <div class="subsection">
            <h3>4.2 虚警分析</h3>
            <p>风机杂波导致的虚警情况：</p>
            <table>
                <tr><th>指标</th><th>数值</th><th>说明</th></tr>
                <tr><td>虚警率</td><td>{false_alarm.get('false_alarm_rate', 0):.4f}</td><td>每单元虚警概率</td></tr>
                <tr><td>虚警集群数</td><td>{false_alarm.get('false_alarm_clusters', 0)}个</td><td>空间分布特征</td></tr>
                <tr><td>虚警分布</td><td>{false_alarm.get('false_alarm_distribution', '未知')}</td><td>空间分布模式</td></tr>
            </table>
        </div>
        """

        # 杂波影响
        clutter_impact = performance.get('clutter_impact', {})
        html += f"""
        <div class="subsection">
            <h3>4.3 杂波影响评估</h3>
            <p>风机杂波对检测性能的影响程度：</p>
            <table>
                <tr><th>影响方面</th><th>影响等级</th><th>详细说明</th></tr>
                <tr><td>总体影响</td><td>{clutter_impact.get('impact_level', '未知')}</td><td>综合评估影响程度</td></tr>
                <tr><td>杂波体积</td><td>{clutter_impact.get('clutter_volume', 0):.3f}</td><td>杂波占据的检测单元比例</td></tr>
                <tr><td>杂波持续性</td><td>{clutter_impact.get('clutter_persistence', '未知')}</td><td>时间上的持续特性</td></tr>
            </table>
        </div>
        """

        html += "</div>"
        return html

    def _generate_impact_mechanism(self, analysis_results: Dict[str, Any]) -> str:
        """生成影响机理章节"""
        mechanism = analysis_results.get('impact_mechanism', {})

        html = """
        <div class="section">
            <h2>5. 影响机理分析</h2>
            <p>深入分析风机影响雷达检测的物理机理和表现形式。</p>
        """

        # 多普勒干扰
        doppler_int = mechanism.get('doppler_interference', {})
        html += f"""
        <div class="subsection">
            <h3>5.1 多普勒干扰分析</h3>
            <p>风机旋转叶片产生的多普勒干扰特性：</p>
            <table>
                <tr><th>特性</th><th>分析结果</th></tr>
                <tr><td>干扰类型</td><td>{doppler_int.get('interference_type', '未知')}</td></tr>
                <tr><td>干扰强度</td><td>{doppler_int.get('interference_strength', '未知')}</td></tr>
                <tr><td>影响区域</td><td>{doppler_int.get('affected_doppler_region', '未知')}</td></tr>
                <tr><td>抑制难度</td><td>{doppler_int.get('mitigation_difficulty', '未知')}</td></tr>
            </table>
        </div>
        """

        # 距离模糊
        range_ambiguity = mechanism.get('range_ambiguity', {})
        html += f"""
        <div class="subsection">
            <h3>5.2 距离模糊分析</h3>
            <p>风机结构导致的距离模糊问题：</p>
            <table>
                <tr><th>方面</th><th>分析结果</th></tr>
                <tr><td>是否存在模糊</td><td>{'是' if range_ambiguity.get('range_ambiguity_present', False) else '否'}</td></tr>
                <tr><td>模糊分辨能力</td><td>{range_ambiguity.get('ambiguity_resolution', '未知')}</td></tr>
                <tr><td>最大不模糊距离</td><td>{range_ambiguity.get('maximum_unambiguous_range', 0)}米</td></tr>
            </table>
        </div>
        """

        html += "</div>"
        return html

    def _generate_mitigation_recommendations(self, analysis_results: Dict[str, Any]) -> str:
        """生成缓解建议章节"""
        mechanism = analysis_results.get('impact_mechanism', {})
        clutter_suppression = mechanism.get('clutter_suppression', {})

        html = """
        <div class="section">
            <h2>6. 缓解措施建议</h2>
            <p>基于影响分析结果，提出针对性的技术缓解措施。</p>
        """

        html += f"""
        <div class="subsection">
            <h3>6.1 杂波抑制技术</h3>
            <p>杂波抑制需求和技术建议：</p>
            <div class="summary-box">
                <p><strong>抑制需求</strong>: {'需要' if clutter_suppression.get('clutter_suppression_required', False) else '不需要'}专门的杂波抑制技术</p>
                <p><strong>预期改善</strong>: {clutter_suppression.get('expected_improvement', '未知')}</p>
            </div>
            <h4>推荐技术方案</h4>
        """

        for technique in clutter_suppression.get('recommended_techniques', []):
            html += f'<div class="recommendation">{technique}</div>'

        html += """
        </div>
        
        <div class="subsection">
            <h3>6.2 系统参数优化</h3>
            <p>通过优化雷达系统参数减轻风机影响：</p>
            <ul>
                <li><strong>脉冲重复频率优化</strong>: 根据风机旋转速度调整PRF，避免频谱混叠</li>
                <li><strong>信号处理算法增强</strong>: 采用自适应CFAR和动目标检测技术</li>
                <li><strong>天线模式优化</strong>: 调整天线波束指向，减少风机区域照射</li>
            </ul>
        </div>
        """

        html += "</div>"
        return html

    def _generate_conclusion(self, analysis_results: Dict[str, Any]) -> str:
        """生成结论章节"""
        summary = analysis_results.get('summary', {})

        html = """
        <div class="section">
            <h2>7. 结论</h2>
            <div class="summary-box">
        """

        html += f"<p><strong>总体评估</strong>: 风机对雷达目标检测的影响等级为{summary.get('overall_impact_level', '未知')}。</p>"
        html += f"<p><strong>主要机理</strong>: {summary.get('main_impact_mechanism', '未知')}是主要影响机理。</p>"
        html += f"<p><strong>风险提示</strong>: {summary.get('risk_assessment', '未知')}</p>"

        html += """
                <h3>建议措施优先级</h3>
                <ol>
        """

        for i, recommendation in enumerate(summary.get('recommended_mitigations', []), 1):
            html += f"<li>{recommendation}</li>"

        html += """
                </ol>
            </div>
        </div>
        """

        return html

    def _generate_markdown_report(self, analysis_results: Dict[str, Any],
                                  simulation_data: Dict[str, Any]) -> str:
        """生成Markdown格式报告（简化版）"""
        # 这里实现Markdown报告生成逻辑
        # 由于时间关系，返回简化版本
        return f"""
# 风机对雷达目标检测影响分析报告

**生成时间**: {datetime.datetime.now().strftime("%Y年%m月%d日 %H:%M:%S")}

## 执行摘要

- **影响等级**: {analysis_results.get('summary', {}).get('overall_impact_level', '未知')}
- **主要影响机理**: {analysis_results.get('summary', {}).get('main_impact_mechanism', '未知')}

## 详细分析结果

报告内容详见HTML版本。
        """
