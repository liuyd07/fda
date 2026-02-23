#!/usr/bin/env python3
"""
相控阵杂波分析器 - 完整示例和测试用例
展示如何使用相控阵杂波分析功能
"""

import numpy as np
import matplotlib.pyplot as plt
from phased_array_interface import PhasedArrayInterface
import time

def example_1_basic_analysis():
    """示例1: 基本相控阵杂波分析"""
    print("示例1: 基本相控阵杂波分析")
    print("=" * 50)
    
    # 创建接口
    interface = PhasedArrayInterface()
    
    # 基本配置
    config = {
        'Nt': 16,                      # 发射阵元数
        'Nr': 4,                       # 接收阵元数
        'd_t': 0.015,                  # 发射阵元间距 1.5cm
        'd_r': 0.015,                  # 接收阵元间距 1.5cm
        'fc': 10e9,                    # 载频 10GHz
        'Tp': 10e-6,                   # 脉冲宽度 10us
        'B': 10e6,                     # 带宽 10MHz
        'PRI_list': [1e-3, 1.1e-3],  # 2个PRI（简化）
        'v_platform': 150,             # 平台速度 150m/s
        'h_platform': 5000,            # 平台高度 5000m
        'clutter_model': 'morchin',    # Morchin杂波模型
        'theta_range': (-45, 45),      # 方位角范围
        'phi_range': (15, 75),         # 俯仰角范围
        'n_clutter_patches': 15,       # 杂波片数（简化）
        'range_bins': 50,              # 距离单元数
        'doppler_bins': 32,            # 多普勒单元数
        'max_range': 8000,             # 最大距离 8km
        'use_gpu': False,              # 使用CPU
        'array_type': 'ula',           # 均匀线阵
    }
    
    # 运行分析
    beam_angles = [-20, -10, 0, 10, 20]  # 5个波束
    results = interface.quick_analysis(beam_angles, **config)
    
    # 显示结果
    summary = results['summary']
    detailed = results['detailed']
    analysis = detailed['clutter_analysis']
    pattern = analysis['array_pattern']
    
    print(f"分析配置:")
    print(f"  阵列规模: {config['Nt']}×{config['Nr']} = {config['Nt']*config['Nr']} 通道")
    print(f"  波束数量: {len(beam_angles)} 个")
    print(f"  杂波片数: {summary['clutter_patches']} 个")
    print(f"  载频: {config['fc']/1e9:.1f} GHz")
    print()
    
    print(f"分析结果:")
    print(f"  仿真时间: {summary['simulation_time']:.2f} 秒")
    print(f"  使用设备: {summary['device_used']}")
    print(f"  峰值多普勒: {summary['peak_doppler']:.1f} Hz")
    print(f"  主波束角度: {summary['main_beam_angle']:.1f}°")
    print(f"  波束宽度: {pattern['beam_width']:.1f}°")
    print(f"  旁瓣电平: {pattern['sidelobe_level']:.1f} dB")
    print(f"  杂波功率: {summary['clutter_power']:.2e}")
    
    print("[OK] 示例1完成\n")
    return results


def example_2_array_comparison():
    """示例2: 不同阵列配置比较"""
    print("示例2: 不同阵列配置比较")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 定义不同的阵列配置
    configs = [
        {
            'name': '小型阵列',
            'Nt': 8, 'Nr': 2, 'd_t': 0.02, 'd_r': 0.02,
            'n_clutter_patches': 9
        },
        {
            'name': '中型阵列',
            'Nt': 16, 'Nr': 4, 'd_t': 0.015, 'd_r': 0.015,
            'n_clutter_patches': 15
        },
        {
            'name': '大型阵列',
            'Nt': 32, 'Nr': 6, 'd_t': 0.01, 'd_r': 0.01,
            'n_clutter_patches': 21
        }
    ]
    
    # 比较配置
    comparison = interface.compare_array_configurations(configs, beam_angles=[-10, 0, 10])
    
    print("配置比较结果:")
    print(f"{'配置':<10} {'规模':<8} {'时间(s)':<8} {'主波束(°)':<10} {'波束宽(°)':<10} {'旁瓣(dB)':<10}")
    print("-" * 70)
    
    for name, results in comparison.items():
        print(f"{name:<10} {results['array_size']:<8} {results['simulation_time']:<8.2f} "
              f"{results['main_beam_angle']:<10.1f} {results['beam_width']:<10.1f} "
              f"{results['sidelobe_level']:<10.1f}")
    
    # 绘制比较图表
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # 1. 仿真时间比较
    names = list(comparison.keys())
    times = [comparison[name]['simulation_time'] for name in names]
    
    axes[0, 0].bar(names, times, color='skyblue', alpha=0.7)
    axes[0, 0].set_ylabel('仿真时间 (秒)')
    axes[0, 0].set_title('不同配置的仿真时间')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 波束宽度比较
    beam_widths = [comparison[name]['beam_width'] for name in names]
    axes[0, 1].bar(names, beam_widths, color='lightcoral', alpha=0.7)
    axes[0, 1].set_ylabel('波束宽度 (度)')
    axes[0, 1].set_title('不同配置的波束宽度')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. 旁瓣电平比较
    sidelobe_levels = [comparison[name]['sidelobe_level'] for name in names]
    axes[1, 0].bar(names, sidelobe_levels, color='lightgreen', alpha=0.7)
    axes[1, 0].set_ylabel('旁瓣电平 (dB)')
    axes[1, 0].set_title('不同配置的旁瓣电平')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 杂波功率比较
    clutter_powers = [comparison[name]['clutter_power'] for name in names]
    axes[1, 1].bar(names, 20*np.log10(clutter_powers), color='gold', alpha=0.7)
    axes[1, 1].set_ylabel('杂波功率 (dB)')
    axes[1, 1].set_title('不同配置的杂波功率')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("[OK] 示例2完成\n")
    return comparison


def example_3_beam_scanning():
    """示例3: 波束扫描分析"""
    print("示例3: 波束扫描分析")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 配置扫描参数
    scan_config = {
        'Nt': 16, 'Nr': 4,
        'n_clutter_patches': 21,
        'range_bins': 100,
        'doppler_bins': 32,
        'use_gpu': False
    }
    
    # 执行波束扫描
    scan_results = interface.scan_beam_angles(
        angle_range=(-30, 30),
        num_beams=13
    )
    
    print(f"扫描参数:")
    print(f"  角度范围: {scan_results['beam_angles'][0]}° 到 {scan_results['beam_angles'][-1]}°")
    print(f"  波束数量: {len(scan_results['beam_angles'])} 个")
    print(f"  最大响应角度: {np.mean(scan_results['peak_angles']):.1f}°")
    print(f"  响应范围: {np.min(scan_results['peak_values']):.2e} 到 {np.max(scan_results['peak_values']):.2e}")
    
    # 绘制扫描结果
    plt.figure(figsize=(12, 8))
    
    plt.subplot(2, 2, 1)
    plt.plot(scan_results['beam_angles'], scan_results['spatial_response'], 'bo-')
    plt.xlabel('波束角度 (°)')
    plt.ylabel('响应强度')
    plt.title('空间响应分布')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 2)
    plt.plot(scan_results['beam_angles'], 20*np.log10(scan_results['spatial_response']), 'ro-')
    plt.xlabel('波束角度 (°)')
    plt.ylabel('响应强度 (dB)')
    plt.title('空间响应分布 (dB)')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 3)
    plt.plot(scan_results['peak_angles'], 'g-', marker='o')
    plt.xlabel('距离单元')
    plt.ylabel('峰值角度 (°)')
    plt.title('不同距离的峰值角度')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(2, 2, 4)
    plt.plot(scan_results['peak_values'], 'b-', marker='s')
    plt.xlabel('距离单元')
    plt.ylabel('峰值响应')
    plt.title('不同距离的峰值响应')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("[OK] 示例3完成\n")
    return scan_results


def example_4_clutter_models():
    """示例4: 不同杂波模型比较"""
    print("示例4: 不同杂波模型比较")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 比较不同杂波模型
    clutter_models = ['morchin', 'sea']
    model_results = {}
    
    for model in clutter_models:
        print(f"测试 {model.upper()} 杂波模型...")
        
        results = interface.quick_analysis(
            clutter_model=model,
            n_clutter_patches=15,
            Nt=16, Nr=4,
            theta_range=(-30, 30),
            phi_range=(10, 60),
            use_gpu=False
        )
        
        analysis = results['detailed']['clutter_analysis']
        model_results[model] = {
            'peak_doppler': analysis['peak_doppler_freq'],
            'clutter_power': analysis['total_clutter_power'],
            'cnr': analysis['clutter_to_noise_ratio'],
            'doppler_bandwidth': analysis['doppler_bandwidth'],
            'simulation_time': results['summary']['simulation_time']
        }
        
        print(f"  峰值多普勒: {model_results[model]['peak_doppler']:.1f} Hz")
        print(f"  杂波功率: {model_results[model]['clutter_power']:.2e}")
        print(f"  CNR: {model_results[model]['cnr']:.1f} dB")
        print(f"  多普勒带宽: {model_results[model]['doppler_bandwidth']:.1f} Hz")
        print()
    
    # 绘制比较结果
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    models = list(model_results.keys())
    
    # 1. 峰值多普勒比较
    peak_dopplers = [model_results[model]['peak_doppler'] for model in models]
    axes[0, 0].bar(models, peak_dopplers, color='skyblue', alpha=0.7)
    axes[0, 0].set_ylabel('峰值多普勒 (Hz)')
    axes[0, 0].set_title('不同杂波模型的峰值多普勒')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. 杂波功率比较
    clutter_powers = [model_results[model]['clutter_power'] for model in models]
    axes[0, 1].bar(models, 20*np.log10(clutter_powers), color='lightcoral', alpha=0.7)
    axes[0, 1].set_ylabel('杂波功率 (dB)')
    axes[0, 1].set_title('不同杂波模型的杂波功率')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 3. CNR比较
    cnrs = [model_results[model]['cnr'] for model in models]
    axes[1, 0].bar(models, cnrs, color='lightgreen', alpha=0.7)
    axes[1, 0].set_ylabel('CNR (dB)')
    axes[1, 0].set_title('不同杂波模型的CNR')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. 仿真时间比较
    sim_times = [model_results[model]['simulation_time'] for model in models]
    axes[1, 1].bar(models, sim_times, color='gold', alpha=0.7)
    axes[1, 1].set_ylabel('仿真时间 (秒)')
    axes[1, 1].set_title('不同杂波模型的仿真时间')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("[OK] 示例4完成\n")
    return model_results


def example_5_performance_benchmark():
    """示例5: 性能基准测试"""
    print("示例5: 性能基准测试")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 性能基准测试
    benchmark = interface.performance_benchmark()
    
    print("性能测试结果:")
    print(f"{'规模':<10} {'CPU时间':<10} {'GPU时间':<10} {'加速比':<10} {'内存(MB)':<10}")
    print("-" * 60)
    
    for name, results in benchmark.items():
        cpu_time = results['cpu_time']
        gpu_time = results['gpu_time']
        speedup = results['speedup']
        memory = results['memory_usage']
        
        gpu_time_str = f"{gpu_time:.2f}" if gpu_time else "N/A"
        speedup_str = f"{speedup:.2f}x" if speedup else "N/A"
        
        print(f"{name:<10} {cpu_time:<10.2f} {gpu_time_str:<10} {speedup_str:<10} {memory:<10.1f}")
    
    # 绘制性能图表
    if benchmark:
        names = list(benchmark.keys())
        cpu_times = [benchmark[name]['cpu_time'] for name in names]
        gpu_times = [benchmark[name]['gpu_time'] for name in names if benchmark[name]['gpu_time']]
        memory_usage = [benchmark[name]['memory_usage'] for name in names]
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # CPU vs GPU时间比较
        x = np.arange(len(names))
        width = 0.35
        
        axes[0].bar(x - width/2, cpu_times, width, label='CPU', color='blue', alpha=0.7)
        if gpu_times:
            axes[0].bar(x + width/2, gpu_times, width, label='GPU', color='red', alpha=0.7)
        axes[0].set_xlabel('系统规模')
        axes[0].set_ylabel('时间 (秒)')
        axes[0].set_title('CPU vs GPU 性能比较')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(names)
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # 内存使用
        axes[1].bar(names, memory_usage, color='green', alpha=0.7)
        axes[1].set_xlabel('系统规模')
        axes[1].set_ylabel('内存使用 (MB)')
        axes[1].set_title('内存使用情况')
        axes[1].grid(True, alpha=0.3)
        
        # 加速比
        if gpu_times:
            speedups = [cpu_times[i] / gpu_times[i] for i in range(len(gpu_times))]
            axes[2].bar(names[:len(speedups)], speedups, color='orange', alpha=0.7)
            axes[2].set_xlabel('系统规模')
            axes[2].set_ylabel('加速比')
            axes[2].set_title('GPU加速比')
            axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    print("[OK] 示例5完成\n")
    return benchmark


def main():
    """主函数 - 运行所有示例"""
    print("相控阵杂波分析器 - 完整示例和测试用例")
    print("展示各种使用场景和分析方法")
    print("=" * 60)
    
    all_results = {}
    
    try:
        # 运行所有示例
        print("开始运行示例...")
        
        all_results['basic'] = example_1_basic_analysis()
        all_results['comparison'] = example_2_array_comparison()
        all_results['scanning'] = example_3_beam_scanning()
        all_results['models'] = example_4_clutter_models()
        all_results['performance'] = example_5_performance_benchmark()
        
        print("=" * 60)
        print("🎉 所有示例运行完成！")
        print()
        print("功能总结:")
        print("✅ 基本相控阵杂波分析")
        print("✅ 多种阵列配置比较")
        print("✅ 波束扫描分析")
        print("✅ 不同杂波模型比较")
        print("✅ 性能基准测试")
        print("✅ GPU加速支持")
        print()
        print("主要特性:")
        print("🔧 相控阵导向矢量计算")
        print("🔧 线性调频脉冲信号")
        print("🔧 发射-杂波片-接收精确建模")
        print("🔧 数字下变频和波束形成")
        print("🔧 STAP空时自适应处理")
        print("🔧 杂波特性分析和可视化")
        print()
        print("调用接口:")
        print("```python")
        print("from phased_array_interface import PhasedArrayInterface")
        print("")
        print("# 创建接口")
        print("interface = PhasedArrayInterface()")
        print("")
        print("# 快速分析")
        print("results = interface.quick_analysis(")
        print("    beam_angles=[-20, -10, 0, 10, 20],")
        print("    Nt=16, Nr=4,")
        print("    clutter_model='morchin'")
        print(")")
        print("```")
        print()
        print("支持的配置:")
        print("• 阵列类型: ULA (均匀线阵), UPA (均匀面阵)")
        print("• 杂波模型: Morchin (地面), Sea (海面)")
        print("• GPU加速: 可选CuPy加速")
        print("• 多种波形: 线性调频, 多PRI")
        print("• 完整信号链: 发射→传播→接收→处理")
        
        print("=" * 60)
        
        return all_results
        
    except Exception as e:
        print(f"❌ 示例运行中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()