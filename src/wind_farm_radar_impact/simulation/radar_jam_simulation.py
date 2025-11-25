import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
from scipy import stats
from radarsimpy import Radar, Transmitter, Receiver
from radarsimpy.simulator import sim_radar
import radarsimpy.processing as proc
import time

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 蒙特卡洛仿真参数设置 ====================
class MonteCarloParameters:
    """蒙特卡洛仿真参数类"""
    def __init__(self):
        # 仿真参数
        self.num_monte_carlo_runs = 30
        self.num_targets_per_run = 10
        
        # 随机参数范围
        self.target_rcs_range = [1, 20]
        self.target_range_range = [100, 2000]
        self.target_angle_range = [-60, 60]
        
        # 干扰机参数随机范围
        self.jammer_power_range = [1000, 10000]
        self.jammer_distance_range = [500, 1500]
        self.jammer_angle_range = [-60, 60]
        
        # 检测参数
        self.detection_threshold = 10

# ==================== 2. 雷达系统设置 ====================
def setup_radar_system():
    """设置雷达系统参数"""
    # 主雷达参数
    tx = Transmitter(f=24.125e9,
                     t=80e-6,
                     tx_power=10,
                     prp=100e-6,
                     pulses=16)

    rx = Receiver(fs=1e6,
                  noise_figure=6,
                  rf_gain=20,
                  load_resistor=1000,
                  baseband_gain=30)

    radar = Radar(transmitter=tx, receiver=rx)
    
    return radar

def setup_jammer_system(jammer_power, jammer_distance, jammer_angle):
    """设置干扰机系统参数 - 修正PRP错误"""
    # 修正：确保PRP >= 脉冲宽度
    pulse_width = 80e-6  # 与雷达相同的脉冲宽度
    prp = 100e-6  # PRP必须大于脉冲宽度
    
    jammer_tx = Transmitter(f=24.125e9,
                            t=pulse_width,  # 使用合理的脉冲宽度
                            tx_power=jammer_power,
                            prp=prp,  # PRP必须大于脉冲宽度
                            pulses=1)

    jammer_rx = Receiver(fs=1e6,
                         noise_figure=6,
                         rf_gain=0,
                         baseband_gain=0)
    
    # 计算干扰机位置
    jammer_x = jammer_distance * np.cos(np.radians(jammer_angle))
    jammer_y = jammer_distance * np.sin(np.radians(jammer_angle))
    jammer_location = np.array([jammer_x, jammer_y, 0])
    
    jammer_radar = Radar(transmitter=jammer_tx, 
                         receiver=jammer_rx, 
                         location=jammer_location)
    
    return jammer_radar, jammer_location

# ==================== 3. 检测性能评估函数 ====================
def evaluate_detection_performance(radar, target_location, target_rcs, jammer_radar=None):
    """评估雷达对特定位置目标的检测性能"""
    target_velocity = np.array([0, 0, 0])
    
    target = {
        'location': target_location,
        'speed': target_velocity, 
        'rcs': target_rcs
    }
    
    try:
        # 运行仿真
        if jammer_radar is None:
            result = sim_radar(radar, [target])
        else:
            result = sim_radar(radar, [target], interference=jammer_radar)
        
        data = result['baseband']
        
        # 信号处理
        range_profile = proc.range_fft(data)
        range_doppler = proc.doppler_fft(range_profile)
        range_doppler_data = np.abs(range_doppler[0, :, :])
        
        # 计算检测指标
        max_power = np.max(range_doppler_data)
        noise_floor = np.median(range_doppler_data) + 1e-10
        
        if max_power <= 0 or noise_floor <= 0:
            return -10, 0, 1e-10, False
        
        power_ratio = max_power / noise_floor
        if power_ratio <= 0:
            db_ratio = -10
        else:
            db_ratio = 20 * np.log10(power_ratio)
        
        db_ratio = np.clip(db_ratio, -20, 100)
        detected = db_ratio >= 10
        
        return db_ratio, max_power, noise_floor, detected
        
    except Exception as e:
        print(f"仿真错误: {e}")
        return -10, 0, 1e-10, False

# ==================== 4. 手动噪声干扰函数 ====================
def add_noise_jammer_signal(radar_signal, jammer_power_db, snr_reduction_db=20):
    """手动添加噪声干扰信号 - 更简单有效的方法"""
    # 计算信号功率
    signal_power = np.mean(np.abs(radar_signal)**2)
    
    # 直接根据干扰功率计算噪声功率
    jammer_power_linear = 10**(jammer_power_db/10)
    noise_power = signal_power * jammer_power_linear
    
    # 生成复高斯噪声
    noise_real = np.random.normal(0, np.sqrt(noise_power/2), radar_signal.shape)
    noise_imag = np.random.normal(0, np.sqrt(noise_power/2), radar_signal.shape)
    jammer_signal = noise_real + 1j * noise_imag
    
    # 添加干扰信号
    jammed_signal = radar_signal + jammer_signal
    
    return jammed_signal

# ==================== 5. 使用手动干扰的检测性能评估函数 ====================
def evaluate_detection_with_manual_jammer(radar, target_location, target_rcs, jammer_power_db=None):
    """使用手动干扰的检测性能评估函数"""
    target_velocity = np.array([0, 0, 0])
    
    target = {
        'location': target_location,
        'speed': target_velocity, 
        'rcs': target_rcs
    }
    
    try:
        # 运行雷达仿真（无干扰）
        result = sim_radar(radar, [target])
        data = result['baseband']
        
        # 如果有干扰，手动添加噪声
        if jammer_power_db is not None:
            data = add_noise_jammer_signal(data, jammer_power_db)
        
        # 信号处理
        range_profile = proc.range_fft(data)
        range_doppler = proc.doppler_fft(range_profile)
        range_doppler_data = np.abs(range_doppler[0, :, :])
        
        # 计算检测指标
        max_power = np.max(range_doppler_data)
        noise_floor = np.median(range_doppler_data) + 1e-10
        
        if max_power <= 0 or noise_floor <= 0:
            return -10, 0, 1e-10, False
        
        power_ratio = max_power / noise_floor
        if power_ratio <= 0:
            db_ratio = -10
        else:
            db_ratio = 20 * np.log10(power_ratio)
        
        db_ratio = np.clip(db_ratio, -20, 100)
        detected = db_ratio >= 10
        
        return db_ratio, max_power, noise_floor, detected
        
    except Exception as e:
        print(f"仿真错误: {e}")
        return -10, 0, 1e-10, False

# ==================== 6. 蒙特卡洛仿真引擎 ====================
class MonteCarloSimulator:
    """蒙特卡洛仿真引擎"""
    
    def __init__(self, params):
        self.params = params
        self.radar = setup_radar_system()
        self.results = []
        
    def generate_random_scenario(self, run_id):
        """生成随机场景"""
        scenario = {}
        scenario['run_id'] = run_id
        scenario['targets'] = []
        
        for i in range(self.params.num_targets_per_run):
            target_rcs = np.random.uniform(*self.params.target_rcs_range)
            target_range = np.random.uniform(*self.params.target_range_range)
            target_angle = np.random.uniform(*self.params.target_angle_range)
            
            target_x = target_range * np.cos(np.radians(target_angle))
            target_y = target_range * np.sin(np.radians(target_angle))
            target_location = np.array([target_x, target_y, 0])
            
            scenario['targets'].append({
                'id': i,
                'rcs': target_rcs,
                'range': target_range,
                'angle': target_angle,
                'location': target_location
            })
        
        # 50%概率有干扰
        scenario['has_jammer'] = np.random.random() > 0.5
        
        if scenario['has_jammer']:
            scenario['jammer_power'] = np.random.uniform(*self.params.jammer_power_range)
            scenario['jammer_distance'] = np.random.uniform(*self.params.jammer_distance_range)
            scenario['jammer_angle'] = np.random.uniform(*self.params.jammer_angle_range)
            
            # 计算干扰功率(dB)
            scenario['jammer_power_db'] = 10 * np.log10(scenario['jammer_power'])
            
            # 设置干扰机（修正了PRP错误）
            jammer_radar, jammer_location = setup_jammer_system(
                scenario['jammer_power'], 
                scenario['jammer_distance'], 
                scenario['jammer_angle']
            )
            
            scenario['jammer_radar'] = jammer_radar
            scenario['jammer_location'] = jammer_location
        else:
            scenario['jammer_radar'] = None
            scenario['jammer_location'] = None
            scenario['jammer_power_db'] = None
            
        return scenario
    
    def run_single_simulation(self, scenario):
        """运行单次仿真"""
        run_results = []
        
        for target in scenario['targets']:
            # 无干扰评估
            snr_no_jam, _, _, detected_no_jam = evaluate_detection_performance(
                self.radar, target['location'], target['rcs']
            )
            
            # 有干扰评估 - 使用手动干扰方法
            if scenario['has_jammer']:
                # 使用手动干扰方法
                sinr_with_jam, _, _, detected_with_jam = evaluate_detection_with_manual_jammer(
                    self.radar, target['location'], target['rcs'], scenario['jammer_power_db']
                )
                
                jammer_effect = not detected_with_jam if detected_no_jam else False
                sinr = sinr_with_jam
            else:
                detected_with_jam = detected_no_jam
                jammer_effect = False
                sinr = snr_no_jam
            
            # 记录结果
            result = {
                'run_id': scenario['run_id'],
                'target_id': target['id'],
                'target_rcs': target['rcs'],
                'target_range': target['range'],
                'target_angle': target['angle'],
                'has_jammer': scenario['has_jammer'],
                'jammer_power': scenario.get('jammer_power', 0),
                'jammer_power_db': scenario.get('jammer_power_db', 0),
                'jammer_distance': scenario.get('jammer_distance', 0),
                'jammer_angle': scenario.get('jammer_angle', 0),
                'snr_no_jam': snr_no_jam,
                'sinr_with_jam': sinr,
                'detected_no_jam': detected_no_jam,
                'detected_with_jam': detected_with_jam,
                'jammer_effect': jammer_effect,
                'detection_loss': detected_no_jam and not detected_with_jam
            }
            
            run_results.append(result)
            
        return run_results
    
    def run_monte_carlo_simulation(self):
        """运行蒙特卡洛仿真"""
        print(f"开始蒙特卡洛仿真，共{self.params.num_monte_carlo_runs}次运行...")
        start_time = time.time()
        
        for run_id in range(self.params.num_monte_carlo_runs):
            if run_id % 10 == 0:
                print(f"进度: {run_id}/{self.params.num_monte_carlo_runs}")
            
            # 生成随机场景
            scenario = self.generate_random_scenario(run_id)
            
            # 运行仿真
            run_results = self.run_single_simulation(scenario)
            
            # 保存结果
            self.results.extend(run_results)
        
        end_time = time.time()
        print(f"蒙特卡洛仿真完成，耗时: {end_time - start_time:.2f}秒")
        print(f"总仿真目标数: {len(self.results)}")
        
        return pd.DataFrame(self.results)

# ==================== 7. 测试干扰效果函数 ====================
def test_jammer_effectiveness():
    """专门测试干扰机效果的函数"""
    print("="*60)
    print("测试干扰机效果")
    print("="*60)
    
    params = MonteCarloParameters()
    radar = setup_radar_system()
    
    # 固定目标参数
    target_range = 1000
    target_angle = 30
    target_rcs = 10
    
    target_x = target_range * np.cos(np.radians(target_angle))
    target_y = target_range * np.sin(np.radians(target_angle))
    target_location = np.array([target_x, target_y, 0])
    
    # 无干扰情况
    snr_no_jam, _, _, detected_no_jam = evaluate_detection_performance(
        radar, target_location, target_rcs
    )
    print(f"无干扰: SNR={snr_no_jam:.1f}dB, 检测={detected_no_jam}")
    
    # 测试不同干扰功率
    jammer_powers_db = [0, 10, 20, 30, 40]  # dB
    for jammer_power_db in jammer_powers_db:
        sinr_with_jam, _, _, detected_with_jam = evaluate_detection_with_manual_jammer(
            radar, target_location, target_rcs, jammer_power_db
        )
        effect = "有效" if not detected_with_jam and detected_no_jam else "无效"
        print(f"干扰功率={jammer_power_db}dB: SINR={sinr_with_jam:.1f}dB, 检测={detected_with_jam}, 干扰{effect}")

# ==================== 8. 分析和可视化函数 ====================
def analyze_monte_carlo_results(results_df):
    """分析蒙特卡洛仿真结果"""
    print("\n" + "="*60)
    print("蒙特卡洛仿真统计分析")
    print("="*60)
    
    # 清理数据
    results_df = results_df.replace([np.inf, -np.inf], np.nan)
    results_df = results_df.dropna(subset=['snr_no_jam', 'sinr_with_jam'])
    
    if len(results_df) == 0:
        print("错误: 所有数据都包含无效值!")
        return None
    
    # 基本统计
    total_targets = len(results_df)
    targets_with_jammer = len(results_df[results_df['has_jammer'] == True])
    targets_without_jammer = len(results_df[results_df['has_jammer'] == False])
    
    print(f"总目标数: {total_targets}")
    print(f"有干扰目标数: {targets_with_jammer} ({targets_with_jammer/total_targets*100:.1f}%)")
    print(f"无干扰目标数: {targets_without_jammer} ({targets_without_jammer/total_targets*100:.1f}%)")
    
    # 检测概率分析
    detection_prob_no_jam = results_df['detected_no_jam'].mean()
    
    print(f"\n检测概率分析:")
    print(f"无干扰检测概率: {detection_prob_no_jam*100:.1f}%")
    
    if targets_with_jammer > 0:
        detection_prob_with_jam = results_df[results_df['has_jammer']]['detected_with_jam'].mean()
        print(f"有干扰检测概率: {detection_prob_with_jam*100:.1f}%")
        detection_prob_reduction = (detection_prob_no_jam - detection_prob_with_jam) / detection_prob_no_jam * 100
        print(f"检测概率降低: {detection_prob_reduction:.1f}%")
    else:
        detection_prob_with_jam = None
    
    # 干扰效果分析
    if targets_with_jammer > 0:
        jammer_effect_rate = results_df[results_df['has_jammer']]['jammer_effect'].mean()
        detection_loss_rate = results_df[results_df['has_jammer']]['detection_loss'].mean()
        
        print(f"\n干扰效果分析:")
        print(f"干扰有效概率: {jammer_effect_rate*100:.1f}%")
        print(f"检测丢失概率: {detection_loss_rate*100:.1f}%")
    else:
        jammer_effect_rate = None
        detection_loss_rate = None
    
    # SNR/SINR统计
    print(f"\n信噪比统计:")
    print(f"无干扰平均SNR: {results_df['snr_no_jam'].mean():.1f} dB")
    print(f"无干扰SNR标准差: {results_df['snr_no_jam'].std():.1f} dB")
    
    if targets_with_jammer > 0:
        jammer_results = results_df[results_df['has_jammer']]
        print(f"有干扰平均SINR: {jammer_results['sinr_with_jam'].mean():.1f} dB")
        print(f"有干扰SINR标准差: {jammer_results['sinr_with_jam'].std():.1f} dB")
    
    return {
        'detection_prob_no_jam': detection_prob_no_jam,
        'detection_prob_with_jam': detection_prob_with_jam,
        'jammer_effect_rate': jammer_effect_rate,
        'detection_loss_rate': detection_loss_rate
    }

def plot_monte_carlo_results(results_df, analysis_results):
    """绘制蒙特卡洛仿真结果"""
    if analysis_results is None:
        print("无法绘图: 分析结果为空")
        return
    
    # 清理数据
    results_df = results_df.replace([np.inf, -np.inf], np.nan)
    results_df = results_df.dropna(subset=['snr_no_jam', 'sinr_with_jam'])
    
    if len(results_df) == 0:
        print("无法绘图: 数据为空")
        return
    
    # 创建图形
    plt.figure(figsize=(15, 10))
    
    # 子图1: 检测概率对比
    plt.subplot(2, 3, 1)
    detection_data = []
    labels = []
    
    if analysis_results['detection_prob_no_jam'] is not None:
        detection_data.append(analysis_results['detection_prob_no_jam'] * 100)
        labels.append('无干扰')
    
    if analysis_results['detection_prob_with_jam'] is not None:
        detection_data.append(analysis_results['detection_prob_with_jam'] * 100)
        labels.append('有干扰')
    
    if detection_data:
        bars = plt.bar(labels, detection_data, color=['blue', 'red'], alpha=0.7)
        plt.ylabel('检测概率 (%)')
        plt.title('检测概率对比')
        
        for bar, value in zip(bars, detection_data):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                    f'{value:.1f}%', ha='center', va='bottom')
    
    # 子图2: SNR/SINR分布
    plt.subplot(2, 3, 2)
    valid_snr = results_df['snr_no_jam'][~results_df['snr_no_jam'].isna()]
    if len(valid_snr) > 0:
        plt.hist(valid_snr, bins=20, alpha=0.7, color='blue', 
                 label=f'无干扰 (μ={valid_snr.mean():.1f}dB)')
    
    jammer_results = results_df[results_df['has_jammer']]
    if len(jammer_results) > 0:
        valid_sinr = jammer_results['sinr_with_jam'][~jammer_results['sinr_with_jam'].isna()]
        if len(valid_sinr) > 0:
            plt.hist(valid_sinr, bins=20, alpha=0.7, color='red',
                     label=f'有干扰 (μ={valid_sinr.mean():.1f}dB)')
    
    plt.axvline(x=10, color='black', linestyle='--', label='检测门限 (10dB)')
    plt.xlabel('SNR/SINR (dB)')
    plt.ylabel('频数')
    plt.title('SNR/SINR分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 检测概率与距离的关系
    plt.subplot(2, 3, 3)
    
    # 按距离分箱计算检测概率
    range_bins = np.linspace(results_df['target_range'].min(), 
                            results_df['target_range'].max(), 10)
    detection_prob_by_range = []
    
    for i in range(len(range_bins)-1):
        bin_data = results_df[
            (results_df['target_range'] >= range_bins[i]) & 
            (results_df['target_range'] < range_bins[i+1])
        ]
        
        if len(bin_data) > 0:
            prob_no_jam = bin_data['detected_no_jam'].mean()
            detection_prob_by_range.append(prob_no_jam)
        else:
            detection_prob_by_range.append(0)
    
    range_centers = (range_bins[:-1] + range_bins[1:]) / 2
    plt.plot(range_centers, [p*100 for p in detection_prob_by_range], 
             'bo-', linewidth=2, label='无干扰')
    
    # 有干扰的情况
    if len(jammer_results) > 0:
        detection_prob_by_range_jam = []
        for i in range(len(range_bins)-1):
            bin_data = jammer_results[
                (jammer_results['target_range'] >= range_bins[i]) & 
                (jammer_results['target_range'] < range_bins[i+1])
            ]
            
            if len(bin_data) > 0:
                prob_with_jam = bin_data['detected_with_jam'].mean()
                detection_prob_by_range_jam.append(prob_with_jam)
            else:
                detection_prob_by_range_jam.append(0)
        
        plt.plot(range_centers, [p*100 for p in detection_prob_by_range_jam], 
                 'ro-', linewidth=2, label='有干扰')
    
    plt.xlabel('距离 (m)')
    plt.ylabel('检测概率 (%)')
    plt.title('检测概率 vs 距离')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4: 检测概率与RCS的关系
    plt.subplot(2, 3, 4)
    
    rcs_bins = np.linspace(results_df['target_rcs'].min(), 
                          results_df['target_rcs'].max(), 8)
    detection_prob_by_rcs = []
    
    for i in range(len(rcs_bins)-1):
        bin_data = results_df[
            (results_df['target_rcs'] >= rcs_bins[i]) & 
            (results_df['target_rcs'] < rcs_bins[i+1])
        ]
        
        if len(bin_data) > 0:
            prob_no_jam = bin_data['detected_no_jam'].mean()
            detection_prob_by_rcs.append(prob_no_jam)
        else:
            detection_prob_by_rcs.append(0)
    
    rcs_centers = (rcs_bins[:-1] + rcs_bins[1:]) / 2
    plt.plot(rcs_centers, [p*100 for p in detection_prob_by_rcs], 
             'bo-', linewidth=2, label='无干扰')
    
    # 有干扰的情况
    if len(jammer_results) > 0:
        detection_prob_by_rcs_jam = []
        for i in range(len(rcs_bins)-1):
            bin_data = jammer_results[
                (jammer_results['target_rcs'] >= rcs_bins[i]) & 
                (jammer_results['target_rcs'] < rcs_bins[i+1])
            ]
            
            if len(bin_data) > 0:
                prob_with_jam = bin_data['detected_with_jam'].mean()
                detection_prob_by_rcs_jam.append(prob_with_jam)
            else:
                detection_prob_by_rcs_jam.append(0)
        
        plt.plot(rcs_centers, [p*100 for p in detection_prob_by_rcs_jam], 
                 'ro-', linewidth=2, label='有干扰')
    
    plt.xlabel('RCS (m²)')
    plt.ylabel('检测概率 (%)')
    plt.title('检测概率 vs RCS')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图5: 干扰效果与干扰机功率的关系
    plt.subplot(2, 3, 5)
    
    if len(jammer_results) > 0:
        # 使用对数坐标
        jammer_power_db = 10 * np.log10(jammer_results['jammer_power'])
        power_bins = np.linspace(jammer_power_db.min(), 
                                jammer_power_db.max(), 6)
        jammer_effect_by_power = []
        
        for i in range(len(power_bins)-1):
            bin_data = jammer_results[
                (jammer_power_db >= power_bins[i]) & 
                (jammer_power_db < power_bins[i+1])
            ]
            
            if len(bin_data) > 0:
                effect_rate = bin_data['jammer_effect'].mean()
                jammer_effect_by_power.append(effect_rate)
            else:
                jammer_effect_by_power.append(0)
        
        power_centers = (power_bins[:-1] + power_bins[1:]) / 2
        plt.plot(power_centers, [p*100 for p in jammer_effect_by_power], 
                 'go-', linewidth=2)
        
        plt.xlabel('干扰机功率 (dB)')
        plt.ylabel('干扰有效概率 (%)')
        plt.title('干扰效果 vs 干扰功率')
        plt.grid(True, alpha=0.3)
    
    # 子图6: 目标分布散点图
    plt.subplot(2, 3, 6)
    
    # 无干扰情况
    detected = results_df[results_df['detected_no_jam']]
    not_detected = results_df[~results_df['detected_no_jam']]
    
    if len(detected) > 0:
        detected_x = detected['target_range'] * np.cos(np.radians(detected['target_angle']))
        detected_y = detected['target_range'] * np.sin(np.radians(detected['target_angle']))
        plt.scatter(detected_x, detected_y, c='green', alpha=0.6, s=10, label='可检测')
    
    if len(not_detected) > 0:
        not_detected_x = not_detected['target_range'] * np.cos(np.radians(not_detected['target_angle']))
        not_detected_y = not_detected['target_range'] * np.sin(np.radians(not_detected['target_angle']))
        plt.scatter(not_detected_x, not_detected_y, c='red', alpha=0.6, s=10, label='不可检测')
    
    plt.plot(0, 0, 'bo', markersize=10, label='雷达')
    
    # 标记干扰机位置
    if len(jammer_results) > 0:
        jammer_locations = jammer_results[['jammer_distance', 'jammer_angle']].drop_duplicates()
        for _, jammer in jammer_locations.iterrows():
            jammer_x = jammer['jammer_distance'] * np.cos(np.radians(jammer['jammer_angle']))
            jammer_y = jammer['jammer_distance'] * np.sin(np.radians(jammer['jammer_angle']))
            plt.plot(jammer_x, jammer_y, 'kx', markersize=10, label='干扰机')
    
    plt.xlabel('X (m)')
    plt.ylabel('Y (m)')
    plt.title('目标检测分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.axis('equal')
    
    plt.tight_layout()
    filepath = 'monte_carlo_simulation_results.png'
    plt.savefig(filepath, dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')    
    plt.show()

# ==================== 9. 主函数 ====================
def main():
    # 先测试干扰机效果
    test_jammer_effectiveness()
    
    # 初始化参数
    params = MonteCarloParameters()
    
    # 创建蒙特卡洛仿真器
    simulator = MonteCarloSimulator(params)
    
    # 运行蒙特卡洛仿真
    results_df = simulator.run_monte_carlo_simulation()
    
    # 分析结果
    analysis_results = analyze_monte_carlo_results(results_df)
    
    if analysis_results is None:
        print("分析失败，无法继续")
        return
    
    # 可视化结果
    plot_monte_carlo_results(results_df, analysis_results)
    
    # 保存结果
    results_df.to_csv('monte_carlo_simulation_results.csv', index=False)
    print(f"\n仿真结果已保存到: monte_carlo_simulation_results.csv")
    
    # 生成报告
    print("\n" + "="*60)
    print("蒙特卡洛仿真综合报告")
    print("="*60)
    
    if analysis_results['detection_prob_no_jam'] is not None:
        n = len(results_df)
        p = analysis_results['detection_prob_no_jam']
        se = np.sqrt(p * (1 - p) / n)
        ci_low = max(0, p - 1.96 * se)
        ci_high = min(1, p + 1.96 * se)
        
        print(f"无干扰检测概率: {p*100:.1f}% (95% CI: [{ci_low*100:.1f}%, {ci_high*100:.1f}%])")
    
    if analysis_results['detection_prob_with_jam'] is not None:
        n = len(results_df[results_df['has_jammer']])
        p = analysis_results['detection_prob_with_jam']
        se = np.sqrt(p * (1 - p) / n)
        ci_low = max(0, p - 1.96 * se)
        ci_high = min(1, p + 1.96 * se)
        
        print(f"有干扰检测概率: {p*100:.1f}% (95% CI: [{ci_low*100:.1f}%, {ci_high*100:.1f}%])")
        
        if analysis_results['detection_prob_no_jam'] is not None:
            reduction = (analysis_results['detection_prob_no_jam'] - p) / analysis_results['detection_prob_no_jam'] * 100
            print(f"检测概率降低: {reduction:.1f}%")
    
    if analysis_results['jammer_effect_rate'] is not None:
        print(f"干扰有效概率: {analysis_results['jammer_effect_rate']*100:.1f}%")
        print(f"检测丢失概率: {analysis_results['detection_loss_rate']*100:.1f}%")
    
    # 干扰效果分类
    if len(results_df[results_df['has_jammer']]) > 0:
        jammer_results = results_df[results_df['has_jammer']]
        effect_categories = {
            '无效果': len(jammer_results[~jammer_results['jammer_effect']]),
            '有效但未丢失检测': len(jammer_results[jammer_results['jammer_effect'] & ~jammer_results['detection_loss']]),
            '导致检测丢失': len(jammer_results[jammer_results['detection_loss']])
        }
        
        print(f"\n干扰效果分类:")
        for category, count in effect_categories.items():
            percentage = count / len(jammer_results) * 100
            print(f"  {category}: {count}次 ({percentage:.1f}%)")

if __name__ == "__main__":
    main()