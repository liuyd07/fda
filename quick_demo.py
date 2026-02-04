#!/usr/bin/env python3
"""
FDA仿真系统快速演示
展示系统的主要功能
"""

import numpy as np
import matplotlib.pyplot as plt
from airborne_fda_clutter_simulator import AirborneFDASimulator

def quick_demo():
    """快速演示FDA仿真系统"""
    print("FDA仿真系统 - 快速演示")
    print("=" * 40)
    
    # 配置参数（中等规模，演示用）
    config = {
        'fc': 10e9,                    # 载频 10GHz
        'Nt': 16,                      # 发射阵元数
        'Nr': 4,                       # 接收阵元数
        'delta_f': 1e3,                # 频偏 1kHz
        'Tp': 10e-6,                   # 脉冲宽度 10us
        'B': 10e6,                     # 带宽 10MHz
        'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],  # 4个不同PRI
        'v_platform': 150,             # 平台速度 150m/s
        'h_platform': 5000,            # 平台高度 5000m
        'clutter_model': 'morchin',    # Morchin杂波模型
        'theta_range': (-45, 45),      # 方位角范围
        'phi_range': (15, 75),         # 俯仰角范围
        'n_clutter_patches': 31,       # 杂波片数
        'range_bins': 100,             # 距离单元数
        'doppler_bins': 64,            # 多普勒单元数
        'max_range': 15000,            # 最大距离 15km
        'Ns': 3,                       # STAP快拍数
        'fs': 20e6,                    # 采样率 20MHz
    }
    
    print(f"仿真配置:")
    print(f"  阵列规模: {config['Nt']}×{config['Nr']} = {config['Nt']*config['Nr']} 通道")
    print(f"  载频: {config['fc']/1e9:.1f} GHz")
    print(f"  平台速度: {config['v_platform']} m/s")
    print(f"  平台高度: {config['h_platform']} m")
    print(f"  杂波模型: {config['clutter_model']}")
    print(f"  杂波片数: {config['n_clutter_patches']}")
    print()
    
    # 创建仿真器
    simulator = AirborneFDASimulator(config)
    
    # 运行仿真
    beam_angles = np.linspace(-30, 30, 5)  # 5个波束方向
    print("开始仿真...")
    results = simulator.run_simulation(beam_angles)
    
    # 显示结果统计
    print(f"\n仿真结果:")
    print(f"  生成杂波片数: {len(results['clutter_patches'])}")
    print(f"  仿真耗时: {results['simulation_time']:.2f}秒")
    print(f"  波束方向数: {len(results['beam_angles'])}")
    print(f"  距离-多普勒数据形状: {results['doppler_data'].shape}")
    
    # 简单可视化
    plot_simple_results(results)
    
    print("\n演示完成！系统运行正常。")
    
    return simulator, results

def plot_simple_results(results):
    """绘制简单结果"""
    doppler_data = results['doppler_data']
    beam_angles = results['beam_angles']
    
    # 创建简单的距离-多普勒图（主波束）
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 主波束距离-多普勒图
    beam_idx = len(beam_angles) // 2
    rd_data = np.abs(doppler_data[beam_idx, :, :])
    
    # 创建距离和多普勒轴
    range_bins = np.arange(rd_data.shape[0]) * 0.15  # 简化的距离轴（km）
    doppler_axis = np.linspace(-500, 500, rd_data.shape[1])  # 简化的多普勒轴（Hz）
    
    im1 = axes[0, 0].pcolormesh(range_bins, doppler_axis, 
                                20*np.log10(rd_data.T + 1e-10), 
                                shading='auto', cmap='jet')
    axes[0, 0].set_xlabel('距离 (km)')
    axes[0, 0].set_ylabel('多普勒频率 (Hz)')
    axes[0, 0].set_title(f'距离-多普勒图 (主波束 {beam_angles[beam_idx]}°)')
    plt.colorbar(im1, ax=axes[0, 0], label='幅度 (dB)')
    
    # 所有波束的距离剖面（固定多普勒）
    doppler_idx = rd_data.shape[1] // 2
    range_profile = np.abs(doppler_data[:, :, doppler_idx])
    
    for i, angle in enumerate(beam_angles):
        axes[0, 1].plot(range_bins, range_profile[i, :], label=f'{angle}°', alpha=0.7)
    
    axes[0, 1].set_xlabel('距离 (km)')
    axes[0, 1].set_ylabel('幅度')
    axes[0, 1].set_title('不同波束的距离剖面（零多普勒）')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 多普勒谱（固定距离）
    range_idx = rd_data.shape[0] // 4
    doppler_spectrum = np.abs(doppler_data[:, range_idx, :])
    
    for i, angle in enumerate(beam_angles):
        axes[1, 0].plot(doppler_axis, doppler_spectrum[i, :], label=f'{angle}°', alpha=0.7)
    
    axes[1, 0].set_xlabel('多普勒频率 (Hz)')
    axes[1, 0].set_ylabel('幅度')
    axes[1, 0].set_title(f'不同波束的多普勒谱（距离 {range_bins[range_idx]:.1f}km）')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # 性能统计
    system_info = {
        '通道数': f"{doppler_data.shape[0]}个波束",
        '距离单元': f"{doppler_data.shape[1]}个",
        '多普勒单元': f"{doppler_data.shape[2]}个",
        '总数据点': f"{doppler_data.size:,}"
    }
    
    y_pos = np.arange(len(system_info))
    axes[1, 1].barh(y_pos, [1]*len(system_info))
    axes[1, 1].set_yticks(y_pos)
    axes[1, 1].set_yticklabels(list(system_info.keys()))
    axes[1, 1].set_xticks([])
    axes[1, 1].set_title('系统规模信息')
    
    # 添加数值标签
    for i, (key, value) in enumerate(system_info.items()):
        axes[1, 1].text(0.5, i, value, ha='center', va='center', fontweight='bold')
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    simulator, results = quick_demo()