import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any, List
import matplotlib.patches as mpatches

class PerformancePlotter:
    """性能绘图器"""
    
    def __init__(self):
        self.fig = None
        self.ax = None
    
    def plot_performance_metrics(self, performance_metrics: Dict[str, Any]) -> plt.Figure:
        """绘制性能指标"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        axes = axes.flatten()
        
        metrics_to_plot = [
            ('average_processing_time', 'Average Processing Time (s)', 'blue'),
            ('total_detections', 'Total Detections', 'green'),
            ('average_detections_per_timestep', 'Avg Detections/Timestep', 'orange'),
            ('max_processing_time', 'Max Processing Time (s)', 'red')
        ]
        
        for i, (metric, title, color) in enumerate(metrics_to_plot):
            if i < len(axes) and metric in performance_metrics:
                axes[i].bar([0], [performance_metrics[metric]], color=color)
                axes[i].set_title(title)
                axes[i].set_ylabel('Value')
                axes[i].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        
        plt.tight_layout()
        return fig
    
    def plot_performance_comparison(self, performance_metrics: Dict[str, Any]) -> plt.Figure:
        """绘制性能对比图"""
        if not performance_metrics:
            print("警告: 无性能指标数据可绘制")
            return None
            
        try:
            fig, axes = plt.subplots(2, 2, figsize=(15, 10))
            axes = axes.flatten()
            
            # 定义要对比的指标
            comparison_metrics = [
                ('total_detections', '总检测数量', 'green'),
                ('average_processing_time', '平均处理时间 (s)', 'blue'),
                ('average_detections_per_timestep', '平均检测数量/时间步', 'orange'),
                ('max_processing_time', '最大处理时间 (s)', 'red')
            ]
            
            for i, (metric, title, color) in enumerate(comparison_metrics):
                if i >= len(axes):
                    break
                    
                scenarios = []
                values = []
                colors = []
                
                # 基准场景
                if 'baseline' in performance_metrics and metric in performance_metrics['baseline']:
                    scenarios.append('基准场景')
                    values.append(performance_metrics['baseline'][metric])
                    colors.append('blue')
                
                # 风电场场景
                if 'wind_farm' in performance_metrics and metric in performance_metrics['wind_farm']:
                    scenarios.append('风电场场景')
                    values.append(performance_metrics['wind_farm'][metric])
                    colors.append('red')
                
                if scenarios and values:
                    bars = axes[i].bar(scenarios, values, color=colors, alpha=0.7)
                    axes[i].set_title(title)
                    axes[i].set_ylabel('值')
                    
                    # 在柱状图上添加数值标签
                    for bar, value in zip(bars, values):
                        height = bar.get_height()
                        axes[i].text(bar.get_x() + bar.get_width()/2, height + 0.01 * max(values),
                                   f'{value:.2f}', ha='center', va='bottom')
                else:
                    # 如果没有数据，隐藏这个子图
                    axes[i].set_visible(False)
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制性能对比图失败: {e}")
            return None
    
    def plot_processing_time_comparison(self, baseline_results: Dict[str, Any], 
                                      wind_farm_results: Dict[str, Any]) -> plt.Figure:
        """绘制处理时间对比图"""
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            baseline_times = []
            wind_farm_times = []
            
            # 提取处理时间
            if 'timesteps' in baseline_results:
                baseline_times = [step.get('simulation_time', 0) for step in baseline_results['timesteps']]
            
            if 'timesteps' in wind_farm_results:
                wind_farm_times = [step.get('simulation_time', 0) for step in wind_farm_results['timesteps']]
            
            if baseline_times and wind_farm_times:
                times = list(range(len(baseline_times)))
                
                ax.plot(times, baseline_times, 'b-', label='基准场景', linewidth=2, alpha=0.7)
                ax.plot(times, wind_farm_times, 'r-', label='风电场场景', linewidth=2, alpha=0.7)
                
                # 添加平均线
                ax.axhline(y=np.mean(baseline_times), color='blue', linestyle='--', 
                          label=f'基准平均: {np.mean(baseline_times):.3f}s')
                ax.axhline(y=np.mean(wind_farm_times), color='red', linestyle='--', 
                          label=f'风电场平均: {np.mean(wind_farm_times):.3f}s')
                
                ax.set_xlabel('时间步')
                ax.set_ylabel('处理时间 (s)')
                ax.set_title('处理时间对比')
                ax.legend()
                ax.grid(True)
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制处理时间对比图失败: {e}")
            return None
    
    def plot_clutter_power_comparison(self, baseline_results: Dict[str, Any], 
                                    wind_farm_results: Dict[str, Any]) -> plt.Figure:
        """绘制杂波功率对比图"""
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            baseline_clutter = []
            wind_farm_clutter = []
            
            # 提取杂波功率
            if 'timesteps' in baseline_results:
                baseline_clutter = [step.get('clutter_analysis', {}).get('mean_power', 0) 
                                 for step in baseline_results['timesteps']]
            
            if 'timesteps' in wind_farm_results:
                wind_farm_clutter = [step.get('clutter_analysis', {}).get('mean_power', 0) 
                                   for step in wind_farm_results['timesteps']]
            
            if baseline_clutter and wind_farm_clutter:
                times = list(range(len(baseline_clutter)))
                
                ax.plot(times, baseline_clutter, 'b-', label='基准场景', linewidth=2, alpha=0.7)
                ax.plot(times, wind_farm_clutter, 'r-', label='风电场场景', linewidth=2, alpha=0.7)
                
                ax.set_xlabel('时间步')
                ax.set_ylabel('平均杂波功率 (dB)')
                ax.set_title('杂波功率对比')
                ax.legend()
                ax.grid(True)
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制杂波功率对比图失败: {e}")
            return None
    
    def plot_impact_level(self, impact_assessment: Dict[str, Any]) -> plt.Figure:
        """绘制影响等级图"""
        try:
            fig, ax = plt.subplots(figsize=(8, 6))
            
            impact_level = impact_assessment.get('overall_impact_level', 'unknown')
            impact_levels = ['无影响', '轻微', '中等', '严重', '灾难性']
            impact_values = [0, 1, 2, 3, 4]
            
            # 映射影响等级到数值
            level_mapping = {
                'none': 0, 'minimal': 1, 'moderate': 2, 'severe': 3, 'catastrophic': 4
            }
            
            current_level = level_mapping.get(impact_level.lower(), 2)
            
            # 创建水平条形图显示影响等级
            ax.barh(impact_levels, [current_level if i == current_level else 0 for i in range(5)], 
                   color='red', alpha=0.7)
            ax.set_xlabel('影响等级')
            ax.set_title('总体影响等级评估')
            ax.set_xlim(0, 4)
            ax.grid(True, axis='x')
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制影响等级图失败: {e}")
            return None
    
    def plot_impact_radar(self, impact_assessment: Dict[str, Any]) -> plt.Figure:
        """绘制影响评估雷达图"""
        try:
            fig, ax = plt.subplots(figsize=(10, 8), subplot_kw=dict(polar=True))
            
            # 定义评估维度
            categories = ['检测性能', '虚警率', '分辨率', '处理时间', '覆盖范围']
            
            # 从影响评估中提取值
            detection_impact = impact_assessment.get('detection_performance_impact', {})
            false_alarm_impact = impact_assessment.get('false_alarm_impact', {})
            
            values = [
                detection_impact.get('impact_score', 0.5) * 100,  # 检测性能影响
                false_alarm_impact.get('impact_score', 0.3) * 100,  # 虚警率影响
                0.7 * 100,  # 分辨率影响（示例值）
                0.4 * 100,  # 处理时间影响（示例值）
                0.6 * 100   # 覆盖范围影响（示例值）
            ]
            
            # 闭合图形
            angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
            angles += angles[:1]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label='影响程度')
            ax.fill(angles, values, alpha=0.25)
            
            # 设置角度标签
            ax.set_xticks(angles[:-1])
            ax.set_xticklabels(categories)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 25, 50, 75, 100])
            ax.set_yticklabels(['0%', '25%', '50%', '75%', '100%'])
            ax.set_title('风电场雷达影响评估雷达图')
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制影响评估雷达图失败: {e}")
            return None
    
    def plot_processing_time_series(self, baseline_results: Dict[str, Any], 
                                  wind_farm_results: Dict[str, Any]) -> plt.Figure:
        """绘制处理时间序列图"""
        try:
            fig, ax = plt.subplots(figsize=(12, 8))  # 增加图形尺寸
            
            baseline_times = []
            wind_farm_times = []
            
            # 提取处理时间
            if 'timesteps' in baseline_results:
                baseline_times = [step.get('simulation_time', 0) for step in baseline_results['timesteps']]
            
            if 'timesteps' in wind_farm_results:
                wind_farm_times = [step.get('simulation_time', 0) for step in wind_farm_results['timesteps']]
            
            # 确保两个时间序列长度相同
            min_length = min(len(baseline_times), len(wind_farm_times))
            if min_length > 0:
                baseline_times = baseline_times[:min_length]
                wind_farm_times = wind_farm_times[:min_length]
                times = list(range(min_length))
                
                # 绘制原始数据
                ax.plot(times, baseline_times, 'b-', label='基准场景', linewidth=1, alpha=0.3)
                ax.plot(times, wind_farm_times, 'r-', label='风电场场景', linewidth=1, alpha=0.3)
                
                # 计算移动平均（窗口大小为5，但不超过数据长度）
                window = min(5, min_length)
                if window > 1:  # 确保窗口大小至少为2
                    try:
                        # 使用有效的卷积计算移动平均
                        baseline_ma = np.convolve(baseline_times, np.ones(window)/window, mode='valid')
                        wind_farm_ma = np.convolve(wind_farm_times, np.ones(window)/window, mode='valid')
                        ma_times = list(range(window-1, min_length))
                        
                        # 检查维度是否匹配
                        if len(ma_times) == len(baseline_ma) and len(ma_times) == len(wind_farm_ma):
                            ax.plot(ma_times, baseline_ma, 'b-', label='基准场景(MA)', linewidth=2)
                            ax.plot(ma_times, wind_farm_ma, 'r-', label='风电场场景(MA)', linewidth=2)
                        else:
                            print(f"警告: 移动平均维度不匹配 - 时间: {len(ma_times)}, 基准MA: {len(baseline_ma)}, 风电场MA: {len(wind_farm_ma)}")
                    except Exception as e:
                        print(f"移动平均计算失败: {e}")
                else:
                    print("警告: 数据长度不足以计算移动平均")
                
                ax.set_xlabel('时间步', fontsize=12)
                ax.set_ylabel('处理时间 (s)', fontsize=12)
                ax.set_title('处理时间序列（含移动平均）', fontsize=14, pad=20)
                ax.legend(fontsize=10)
                ax.grid(True)
                
                # 添加统计信息
                baseline_mean = np.mean(baseline_times) if baseline_times else 0
                wind_farm_mean = np.mean(wind_farm_times) if wind_farm_times else 0
                
                # 在图表上添加统计信息
                stats_text = f'基准平均: {baseline_mean:.3f}s\n风电场平均: {wind_farm_mean:.3f}s'
                ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                      verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            else:
                # 如果没有数据，显示提示信息
                ax.text(0.5, 0.5, '无处理时间数据', transform=ax.transAxes, 
                      ha='center', va='center', fontsize=14)
                ax.set_title('处理时间序列')
            
            # 使用安全的布局调整
            try:
                plt.tight_layout()
            except:
                fig.subplots_adjust(left=0.1, bottom=0.15, right=0.95, top=0.9)
            
            return fig
            
        except Exception as e:
            print(f"绘制处理时间序列图失败: {e}")
            # 返回一个空的图形
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.text(0.5, 0.5, f'错误: {e}', transform=ax.transAxes, 
                  ha='center', va='center', fontsize=12)
            ax.set_title('处理时间序列图生成失败')
            return fig
    
    def plot_detection_comparison(self, baseline_results: Dict[str, Any], 
                                wind_farm_results: Dict[str, Any]) -> plt.Figure:
        """绘制检测数量对比图"""
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            baseline_detections = []
            wind_farm_detections = []
            
            # 提取检测数量
            if 'timesteps' in baseline_results:
                for step in baseline_results['timesteps']:
                    if 'detections' in step and 'associated_detections' in step['detections']:
                        baseline_detections.append(len(step['detections']['associated_detections']))
                    else:
                        baseline_detections.append(0)
            
            if 'timesteps' in wind_farm_results:
                for step in wind_farm_results['timesteps']:
                    if 'detections' in step and 'associated_detections' in step['detections']:
                        wind_farm_detections.append(len(step['detections']['associated_detections']))
                    else:
                        wind_farm_detections.append(0)
            
            if baseline_detections and wind_farm_detections:
                times = list(range(len(baseline_detections)))
                
                ax.plot(times, baseline_detections, 'b-', label='基准场景', linewidth=2)
                ax.plot(times, wind_farm_detections, 'r-', label='风电场场景', linewidth=2)
                
                ax.set_xlabel('时间步')
                ax.set_ylabel('检测数量')
                ax.set_title('检测数量对比')
                ax.legend()
                ax.grid(True)
            
            plt.tight_layout()
            return fig
            
        except Exception as e:
            print(f"绘制检测数量对比图失败: {e}")
            return None