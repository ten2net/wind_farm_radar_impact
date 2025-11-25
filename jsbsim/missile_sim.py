import jsbsim
import numpy as np
import matplotlib.pyplot as plt
import os
import sys

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def check_jsbsim_installation():
    """检查JSBSim安装情况"""
    try:
        # 尝试创建JSBSim实例
        fdme = jsbsim.FGFDMExec(None)
        print("JSBSim导入成功")
        return True
    except Exception as e:
        print(f"JSBSim导入失败: {e}")
        print("请确保已正确安装JSBSim及其Python绑定")
        return False

def find_jsbsim_data_path():
    """查找JSBSim数据文件路径"""
    # 可能的JSBSim数据路径
    possible_paths = [
        "/usr/share/jsbsim",  # Linux系统
        "/usr/local/share/jsbsim",  # macOS或自定义安装
        "C:/JSBSim",  # Windows系统
        os.path.join(os.path.expanduser("~"), "JSBSim"),  # 用户目录
        os.path.dirname(os.path.abspath(__file__)),  # 当前目录
    ]
    
    for path in possible_paths:
        aircraft_path = os.path.join(path, "aircraft")
        if os.path.exists(aircraft_path) and os.path.exists(os.path.join(aircraft_path, "f16")):
            print(f"找到JSBSim数据路径: {path}")
            return path
    
    print("未找到JSBSim数据文件")
    print("请从 https://github.com/JSBSim-Team/jsbsim 下载数据文件")
    return None

def run_f16_simulation():
    """运行F-16仿真"""
    # 检查安装
    if not check_jsbsim_installation():
        return None
    
    # # 查找数据路径
    # data_path = find_jsbsim_data_path()
    # if data_path is None:
    #     return None
    
    try:
        # 创建JSBSim实例
        fdme = jsbsim.FGFDMExec(None)
        fdme.set_aircraft_path('aircraft')
        
        # 加载F-16模型
        print("正在加载F-16模型...")
        success = fdme.load_model("f16")
        if not success:
            print("无法加载F-16模型")
            return None
        
        # 设置初始条件
        fdme.set_property_value("ic/h-sl-ft", 10000)  # 初始高度10000英尺
        fdme.set_property_value("ic/vc-kts", 300)     # 初始速度300节
        fdme.set_property_value("ic/psi-true-deg", 0) # 初始航向0度（北）
        
        # 设置仿真参数
        fdme.set_dt(0.1)  # 时间步长0.1秒
        fdme.do_trim(1)   # 配平飞机
        
        # 存储仿真结果
        results = {
            'time': [],
            'altitude': [],
            'velocity': [],
            'pitch': [],
            'roll': [],
            'heading': [],
            'latitude': [],
            'longitude': []
        }
        
        # 运行仿真
        print("开始仿真...")
        max_steps = 500  # 最多运行500步（50秒）
        
        for step in range(max_steps):
            # 运行一个时间步
            if not fdme.run():
                print(f"仿真在第{step}步停止")
                break
            
            # 获取当前时间
            t = fdme.get_property_value("simulation/sim-time-sec")
            
            # 记录数据
            results['time'].append(t)
            results['altitude'].append(fdme.get_property_value("position/h-sl-ft"))
            results['velocity'].append(fdme.get_property_value("velocities/vt-fps"))
            results['pitch'].append(fdme.get_property_value("attitude/theta-deg"))
            results['roll'].append(fdme.get_property_value("attitude/phi-deg"))
            results['heading'].append(fdme.get_property_value("attitude/psi-deg"))
            results['latitude'].append(fdme.get_property_value("position/lat-gc-deg"))
            results['longitude'].append(fdme.get_property_value("position/long-gc-deg"))
            
            # 简单的控制逻辑
            if t < 10:
                # 前10秒：保持水平飞行
                fdme.set_property_value("fcs/elevator-cmd-norm", 0.0)
                fdme.set_property_value("fcs/aileron-cmd-norm", 0.0)
                fdme.set_property_value("fcs/rudder-cmd-norm", 0.0)
                fdme.set_property_value("fcs/throttle-cmd-norm", 0.7)
            elif t < 20:
                # 10-20秒：爬升
                fdme.set_property_value("fcs/elevator-cmd-norm", -0.2)
                fdme.set_property_value("fcs/throttle-cmd-norm", 0.9)
            elif t < 30:
                # 20-30秒：右转
                fdme.set_property_value("fcs/aileron-cmd-norm", 0.3)
                fdme.set_property_value("fcs/elevator-cmd-norm", 0.0)
            else:
                # 30秒后：水平飞行
                fdme.set_property_value("fcs/elevator-cmd-norm", 0.0)
                fdme.set_property_value("fcs/aileron-cmd-norm", 0.0)
                fdme.set_property_value("fcs/throttle-cmd-norm", 0.7)
        
        print(f"仿真完成，共运行 {len(results['time'])} 步")
        return results
        
    except Exception as e:
        print(f"仿真过程中出错: {e}")
        return None

def plot_results(results):
    """绘制仿真结果"""
    if results is None or len(results['time']) == 0:
        print("无数据可绘制")
        return
    
    # 创建图表
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # 高度 vs 时间
    axes[0, 0].plot(results['time'], results['altitude'])
    axes[0, 0].set_xlabel('时间 (秒)')
    axes[0, 0].set_ylabel('高度 (英尺)')
    axes[0, 0].set_title('高度变化')
    axes[0, 0].grid(True)
    
    # 速度 vs 时间
    axes[0, 1].plot(results['time'], results['velocity'])
    axes[0, 1].set_xlabel('时间 (秒)')
    axes[0, 1].set_ylabel('速度 (英尺/秒)')
    axes[0, 1].set_title('速度变化')
    axes[0, 1].grid(True)
    
    # 姿态角
    axes[0, 2].plot(results['time'], results['pitch'], label='俯仰角')
    axes[0, 2].plot(results['time'], results['roll'], label='滚转角')
    axes[0, 2].plot(results['time'], results['heading'], label='航向角')
    axes[0, 2].set_xlabel('时间 (秒)')
    axes[0, 2].set_ylabel('角度 (度)')
    axes[0, 2].set_title('姿态角变化')
    axes[0, 2].legend()
    axes[0, 2].grid(True)
    
    # 轨迹图
    axes[1, 0].plot(results['longitude'], results['latitude'])
    axes[1, 0].set_xlabel('经度 (度)')
    axes[1, 0].set_ylabel('纬度 (度)')
    axes[1, 0].set_title('地面轨迹')
    axes[1, 0].grid(True)
    
    # 高度 vs 经度
    axes[1, 1].plot(results['longitude'], results['altitude'])
    axes[1, 1].set_xlabel('经度 (度)')
    axes[1, 1].set_ylabel('高度 (英尺)')
    axes[1, 1].set_title('高度-经度剖面')
    axes[1, 1].grid(True)
    
    # 3D轨迹
    ax_3d = fig.add_subplot(2, 3, 6, projection='3d')
    ax_3d.plot(results['longitude'], results['latitude'], results['altitude'])
    ax_3d.set_xlabel('经度 (度)')
    ax_3d.set_ylabel('纬度 (度)')
    ax_3d.set_zlabel('高度 (英尺)')
    ax_3d.set_title('3D轨迹')
    
    plt.tight_layout()
    plt.savefig('f16_sim_results.png')
    plt.show()

def main():
    """主函数"""
    print("JSBSim F-16 仿真示例")
    print("=" * 50)
    
    # 运行仿真
    results = run_f16_simulation()
    
    # 绘制结果
    if results is not None:
        plot_results(results)
        
        # 打印一些统计信息
        print("\n仿真统计:")
        print(f"仿真时间: {results['time'][-1]:.1f} 秒")
        print(f"最终高度: {results['altitude'][-1]:.1f} 英尺")
        print(f"最终速度: {results['velocity'][-1]:.1f} 英尺/秒")
        print(f"最终位置: 经度 {results['longitude'][-1]:.4f}°, 纬度 {results['latitude'][-1]:.4f}°")
    else:
        print("仿真失败")

if __name__ == "__main__":
    main()