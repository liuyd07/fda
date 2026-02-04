#!/usr/bin/env python3
"""
机载频控阵杂波仿真演示程序
演示如何使用FDA仿真器进行杂波建模和信号处理
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from airborne_fda_clutter_simulator import AirborneFDASimulator

def demo_basic_simulation():
    """基本仿真演示"""
    print("=== 基本FDA杂波仿真演示 ===\n")
    
    # 基本配置
    config = {
        'fc': 10e9,                    # 载频 10GHz
        'Nt': 32,                      # 发射阵元数 (减小以提高演示速度)
        'Nr': 4,                       # 接收阵元数
        'delta_f': 1e3,                # 频偏 1kHz
        'Tp': 10e-6,                   # 脉冲宽度 10us
        'B': 10e6,                     # 带宽 10MHz
        'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],  # 4个不同PRI
        'v_platform': 150,             # 平台速度 150m/s
        'h_platform': 5000,            # 平台高度 5000m
        'clutter_model': 'morchin',    # Morchin杂波模型
        'theta_range': (-60, 60),      # 方位角范围
        'phi_range': (10, 80),         # 俯仰角范围
        'n_clutter_patches': 45,       # 杂波片数
        'range_bins': 200,             # 距离单元数
        'doppler_bins': 64,            # 多普勒单元数
        'max_range': 20000,            # 最大距离 20km
        'Ns': 3,                       # STAP快拍数
        'fs': 20e6,                    # 采样率 20MHz
    }
    
    # 创建仿真器
    simulator = AirborneFDASimulator(config)
    
    print(f"仿真参数:")
    print(f"  阵列规模: {config['Nt']}×{config['Nr']} = {config['Nt']*config['Nr']} 通道")
    print(f"  载频: {config['fc']/1e9:.1f} GHz")
    print(f"  平台速度: {config['v_platform']} m/s")
    print(f"  平台高度: {config['h_platform']} m")
    print(f"  杂波模型: {config['clutter_model']}")
    print(f"  杂波片数: {config['n_clutter_patches']}")
    print()
    
    # 运行仿真
    beam_angles = np.linspace(-30, 30, 5)  # 5个波束方向
    results = simulator.run_simulation(beam_angles)
    
    # 绘制结果
    simulator.plot_results(results)
    
    return simulator, results

def demo_performance_comparison():
    """性能对比演示"""
    print("\n=== 性能对比演示 ===\n")
    
    configs = [
        {'Nt': 16, 'Nr': 2, 'name': '超小型'},
        {'Nt': 32, 'Nr': 4, 'name': '小型'},
        {'Nt': 64, 'Nr': 6, 'name': '中型'},
    ]
    
    base_config = {
        'fc': 10e9, 'delta_f': 1e3, 'Tp': 10e-6, 'B': 10e6,
        'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],
        'v_platform': 150, 'h_platform': 5000,
        'clutter_model': 'morchin', 'theta_range': (-30, 30),
        'phi_range': (20, 60), 'n_clutter_patches': 21,
        'range_bins': 100, 'doppler_bins': 32,
        'max_range': 10000, 'Ns': 2, 'fs': 20e6,
    }
    
    performance_results = []
    
    for config in configs:
        # 合并配置
        sim_config = base_config.copy()
        sim_config.update(config)
        
        print(f"测试 {config['name']} 系统 ({config['Nt']}×{config['Nr']} = {config['Nt']*config['Nr']} 通道)")
        
        simulator = AirborneFDASimulator(sim_config)
        
        # 运行仿真并计时
        start_time = time.time()
        beam_angles = np.linspace(-20, 20, 3)
        results = simulator.run_simulation(beam_angles)
        end_time = time.time()
        
        simulation_time = end_time - start_time
        memory_usage = config['Nt'] * config['Nr'] * 4 * 100 * 16 / (1024**2)  # MB
        
        performance_results.append({
            'name': config['name'],
            'channels': config['Nt'] * config['Nr'],
            'time': simulation_time,
            'memory': memory_usage
        })
        
        print(f"  仿真时间: {simulation_time:.2f}秒")
        print(f"  内存估算: {memory_usage:.1f} MB")
        print(f"  杂波片数: {len(results['clutter_patches'])}")
        print()
    
    # 绘制性能对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    names = [r['name'] for r in performance_results]
    channels = [r['channels'] for r in performance_results]
    times = [r['time'] for r in performance_results]
    memories = [r['memory'] for r in performance_results]
    
    # 时间对比
    ax1.bar(names, times, color='skyblue', alpha=0.7)
    ax1.set_xlabel('系统规模')
    ax1.set_ylabel('仿真时间 (秒)')
    ax1.set_title('不同规模系统的仿真时间')
    ax1.grid(True, alpha=0.3)
    
    # 添加通道数标注
    for i, (name, channel) in enumerate(zip(names, channels)):
        ax1.text(i, times[i] + max(times)*0.02, f'{channel}ch', 
                ha='center', va='bottom', fontsize=9)
    
    # 内存对比
    ax2.bar(names, memories, color='lightcoral', alpha=0.7)
    ax2.set_xlabel('系统规模')
    ax2.set_ylabel('内存使用 (MB)')
    ax2.set_title('不同规模系统的内存需求')
    ax2.grid(True, alpha=0.3)
    
    # 添加通道数标注
    for i, (name, channel) in enumerate(zip(names, channels)):
        ax2.text(i, memories[i] + max(memories)*0.02, f'{channel}ch', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()
    
    return performance_results

def demo_clutter_models():
    """杂波模型对比演示"""
    print("\n=== 杂波模型对比演示 ===\n")
    
    base_config = {
        'fc': 10e9, 'Nt': 32, 'Nr': 4, 'delta_f': 1e3,
        'Tp': 10e-6, 'B': 10e6, 'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],
        'v_platform': 150, 'h_platform': 5000,
        'theta_range': (-45, 45), 'phi_range': (15, 70),
        'n_clutter_patches': 31, 'range_bins': 150, 'doppler_bins': 64,
        'max_range': 15000, 'Ns': 3, 'fs': 20e6,
    }
    
    models = ['morchin', 'sea']
    model_results = {}
    
    for model in models:
        print(f"测试 {model.upper()} 杂波模型...")
        
        config = base_config.copy()
        config['clutter_model'] = model
        
        simulator = AirborneFDASimulator(config)
        beam_angles = np.linspace(-30, 30, 5)
        results = simulator.run_simulation(beam_angles)
        
        model_results[model] = results
        
        print(f"  生成杂波片数: {len(results['clutter_patches'])}")
        print()
    
    # 绘制杂波模型对比
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for model_idx, model in enumerate(models):
        results = model_results[model]
        doppler_data = results['doppler_data']
        
        # 距离轴
        range_bins = np.arange(doppler_data.shape[1]) * (c / (2 * base_config['fs'])) / 1000
        doppler_axis = np.fft.fftshift(np.fft.fftfreq(len(base_config['PRI_list']), base_config['PRI_list'][0])) * 1000
        
        # 主波束距离-多普勒图
        beam_idx = len(results['beam_angles']) // 2
        rd_data = np.abs(doppler_data[beam_idx, :, :])
        
        im = axes[model_idx, 0].pcolormesh(range_bins, doppler_axis, 
                                           20*np.log10(rd_data.T + 1e-10), 
                                           shading='auto', cmap='jet')
        axes[model_idx, 0].set_xlabel('距离 (km)')
        axes[model_idx, 0].set_ylabel('多普勒频率 (kHz)')
        axes[model_idx, 0].set_title(f'{model.upper()}模型 - 距离-多普勒图')
        plt.colorbar(im, ax=axes[model_idx, 0], label='幅度 (dB)')
        
        # 方位-多普勒图
        range_idx = doppler_data.shape[1] // 3
        ad_data = np.abs(doppler_data[:, range_idx, :]).T
        
        im2 = axes[model_idx, 1].pcolormesh(results['beam_angles'], doppler_axis, 
                                            20*np.log10(ad_data + 1e-10), 
                                            shading='auto', cmap='jet')
        axes[model_idx, 1].set_xlabel('方位角度 (°)')
        axes[model_idx, 1].set_ylabel('多普勒频率 (kHz)')
        axes[model_idx, 1].set_title(f'{model.upper()}模型 - 方位-多普勒图')
        plt.colorbar(im2, ax=axes[model_idx, 1], label='幅度 (dB)')
    
    plt.tight_layout()
    plt.show()
    
    return model_results

def demo_pri_ambiguity_resolution():
    """PRI解模糊演示"""
    print("\n=== PRI解模糊演示 ===\n")
    
    # 不同PRI配置
    pri_configs = [
        {'PRI_list': [1e-3], 'name': '单一PRI'},
        {'PRI_list': [1e-3, 1.1e-3], 'name': '2个PRI'},
        {'PRI_list': [1e-3, 1.1e-3, 1.2e-3], 'name': '3个PRI'},
        {'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3], 'name': '4个PRI'},
    ]
    
    base_config = {
        'fc': 10e9, 'Nt': 32, 'Nr': 4, 'delta_f': 1e3,
        'Tp': 10e-6, 'B': 10e6, 'v_platform': 150, 'h_platform': 5000,
        'clutter_model': 'morchin', 'theta_range': (-30, 30),
        'phi_range': (20, 60), 'n_clutter_patches': 25,
        'range_bins': 120, 'doppler_bins': 64,
        'max_range': 12000, 'Ns': 2, 'fs': 20e6,
    }
    
    pri_results = {}
    
    for pri_config in pri_configs:
        print(f"测试 {pri_config['name']}...")
        
        config = base_config.copy()
        config.update(pri_config)
        
        simulator = AirborneFDASimulator(config)
        beam_angles = np.linspace(-20, 20, 3)
        results = simulator.run_simulation(beam_angles)
        
        pri_results[pri_config['name']] = results
        
        # 分析模糊度
        doppler_data = results['doppler_data']
        max_doppler = np.max(np.abs(doppler_data))
        
        print(f"  最大多普勒幅度: {max_doppler:.2e}")
        print(f"  脉冲数: {len(pri_config['PRI_list'])}")
        print()
    
    # 绘制PRI解模糊效果
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, (name, results) in enumerate(pri_results.items()):
        doppler_data = results['doppler_data']
        
        # 主波束距离-多普勒图
        beam_idx = len(results['beam_angles']) // 2
        rd_data = np.abs(doppler_data[beam_idx, :, :])
        
        range_bins = np.arange(rd_data.shape[0]) * (c / (2 * base_config['fs'])) / 1000
        doppler_axis = np.fft.fftshift(np.fft.fftfreq(len(list(pri_results.values())[idx]['beam_angles']), 1e-3)) * 1000
        
        im = axes[idx].pcolormesh(range_bins, doppler_axis[:rd_data.shape[1]], 
                                   20*np.log10(rd_data.T + 1e-10), 
                                   shading='auto', cmap='jet')
        axes[idx].set_xlabel('距离 (km)')
        axes[idx].set_ylabel('多普勒频率 (kHz)')
        axes[idx].set_title(f'{name} - 距离-多普勒图')
        plt.colorbar(im, ax=axes[idx], label='幅度 (dB)')
    
    plt.tight_layout()
    plt.show()
    
    return pri_results

def main():
    """主演示函数"""
    print("机载频控阵杂波仿真系统演示")
    print("=" * 50)
    
    # 导入光速常数
    global c
    from scipy.constants import c
    
    try:
        # 1. 基本仿真演示
        simulator1, results1 = demo_basic_simulation()
        
        # 2. 性能对比演示
        performance_results = demo_performance_comparison()
        
        # 3. 杂波模型对比演示
        model_results = demo_clutter_models()
        
        # 4. PRI解模糊演示
        pri_results = demo_pri_ambiguity_resolution()
        
        print("\n=== 演示完成 ===")
        print("所有演示已成功运行！")
        print("您可以查看生成的图表来了解不同配置的仿真结果。")
        
        return {
            'basic': (simulator1, results1),
            'performance': performance_results,
            'models': model_results,
            'pri': pri_results
        }
        
    except Exception as e:
        print(f"演示过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    demo_results = main()