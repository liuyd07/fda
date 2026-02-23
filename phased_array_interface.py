#!/usr/bin/env python3
"""
相控阵杂波分析器调用接口和测试用例
提供完整的API接口和多种测试场景
"""

import numpy as np
import matplotlib.pyplot as plt
from phased_array_clutter_analyzer import PhasedArrayClutterAnalyzer
import time

class PhasedArrayInterface:
    """
    相控阵杂波分析器接口类
    提供简化的API接口
    """
    
    def __init__(self, config: dict = None):
        """
        初始化接口
        
        Args:
            config: 配置字典，如果为None则使用默认配置
        """
        self.default_config = {
            'fc': 10e9,                    # 载频 10GHz
            'Nt': 32,                      # 发射阵元数
            'Nr': 4,                       # 接收阵元数
            'd_t': 0.015,                  # 发射阵元间距 1.5cm
            'd_r': 0.015,                  # 接收阵元间距 1.5cm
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
            'array_type': 'ula',           # 均匀线阵
            'use_gpu': True,               # 使用GPU加速
        }
        
        if config:
            self.default_config.update(config)
        
        self.analyzer = None
    
    def create_analyzer(self, config_overrides: dict = None) -> PhasedArrayClutterAnalyzer:
        """
        创建相控阵分析器
        
        Args:
            config_overrides: 配置覆盖字典
            
        Returns:
            相控阵分析器实例
        """
        config = self.default_config.copy()
        if config_overrides:
            config.update(config_overrides)
        
        self.analyzer = PhasedArrayClutterAnalyzer(config)
        return self.analyzer
    
    def quick_analysis(self, beam_angles: list = None, **kwargs) -> dict:
        """
        快速分析接口
        
        Args:
            beam_angles: 波束角度列表
            **kwargs: 其他配置参数
            
        Returns:
            分析结果字典
        """
        # 创建分析器
        analyzer = self.create_analyzer(kwargs)
        
        # 设置波束角度
        if beam_angles is None:
            beam_angles = [-20, -10, 0, 10, 20]
        
        # 运行分析
        results = analyzer.run_phased_array_analysis(np.array(beam_angles))
        
        # 提取关键信息
        summary = {
            'simulation_time': results['simulation_time'],
            'device_used': results['device_used'],
            'clutter_patches': len(results['clutter_patches']),
            'peak_doppler': results['clutter_analysis']['peak_doppler_freq'],
            'main_beam_angle': results['clutter_analysis']['main_lobe_angle'],
            'clutter_power': results['clutter_analysis']['total_clutter_power'],
            'beam_width': results['clutter_analysis']['array_pattern']['beam_width'],
            'sidelobe_level': results['clutter_analysis']['array_pattern']['sidelobe_level'],
            'data_shape': results['stap_data'].shape
        }
        
        return {'summary': summary, 'detailed': results}
    
    def compare_array_configurations(self, configs: list, beam_angles: list = None) -> dict:
        """
        比较不同阵列配置
        
        Args:
            configs: 配置列表
            beam_angles: 波束角度列表
            
        Returns:
            比较结果字典
        """
        if beam_angles is None:
            beam_angles = [-15, 0, 15]
        
        comparison_results = {}
        
        for i, config in enumerate(configs):
            print(f"测试配置 {i+1}/{len(configs)}: {config.get('name', f'Config_{i+1}')}")
            
            # 创建分析器
            analyzer = self.create_analyzer(config)
            
            # 运行分析
            start_time = time.time()
            results = analyzer.run_phased_array_analysis(np.array(beam_angles))
            end_time = time.time()
            
            # 提取关键指标
            analysis = results['clutter_analysis']
            config_name = config.get('name', f'Config_{i+1}')
            
            comparison_results[config_name] = {
                'simulation_time': end_time - start_time,
                'device_used': results['device_used'],
                'array_size': f"{config.get('Nt', 32)}×{config.get('Nr', 4)}",
                'peak_doppler': analysis['peak_doppler_freq'],
                'main_beam_angle': analysis['main_lobe_angle'],
                'clutter_power': analysis['total_clutter_power'],
                'beam_width': analysis['array_pattern']['beam_width'],
                'sidelobe_level': analysis['array_pattern']['sidelobe_level'],
                'doppler_bandwidth': analysis['doppler_bandwidth'],
                'cnr': analysis['clutter_to_noise_ratio']
            }
        
        return comparison_results
    
    def scan_beam_angles(self, angle_range: tuple = (-30, 30), num_beams: int = 11) -> dict:
        """
        扫描不同波束角度的杂波响应
        
        Args:
            angle_range: 角度范围 (start, end)
            num_beams: 波束数量
            
        Returns:
            扫描结果字典
        """
        beam_angles = np.linspace(angle_range[0], angle_range[1], num_beams)
        
        print(f"扫描波束角度: {angle_range[0]}° 到 {angle_range[1]}° ({num_beams}个波束)")
        
        # 创建分析器
        analyzer = self.create_analyzer()
        
        # 运行分析
        results = analyzer.run_phased_array_analysis(beam_angles)
        
        # 提取扫描数据
        analysis = results['clutter_analysis']
        scan_data = {
            'beam_angles': beam_angles.tolist(),
            'spatial_response': analysis['spatial_distribution'].tolist(),
            'peak_angles': [],
            'peak_values': []
        }
        
        # 找到每个距离单元的峰值角度
        stap_data = results['stap_data']
        for range_idx in range(stap_data.shape[1]):
            range_response = stap_data[:, range_idx, stap_data.shape[2]//2]  # 零多普勒
            peak_idx = np.argmax(np.abs(range_response))
            scan_data['peak_angles'].append(beam_angles[peak_idx])
            scan_data['peak_values'].append(np.abs(range_response[peak_idx]))
        
        return scan_data
    
    def performance_benchmark(self, sizes: list = None) -> dict:
        """
        性能基准测试
        
        Args:
            sizes: 测试规模列表
            
        Returns:
            性能测试结果
        """
        if sizes is None:
            sizes = [
                {'Nt': 16, 'Nr': 4, 'name': '小型'},
                {'Nt': 32, 'Nr': 6, 'name': '中型'},
                {'Nt': 64, 'Nr': 8, 'name': '大型'},
            ]
        
        benchmark_results = {}
        
        for size in sizes:
            config = size.copy()
            config.update({
                'n_clutter_patches': 21,  # 减少杂波片数以提高速度
                'range_bins': 100,
                'doppler_bins': 32
            })
            
            print(f"性能测试: {size['name']} ({size['Nt']}×{size['Nr']})")
            
            # 测试CPU
            config_cpu = config.copy()
            config_cpu['use_gpu'] = False
            analyzer_cpu = self.create_analyzer(config_cpu)
            
            start_time = time.time()
            results_cpu = analyzer_cpu.run_phased_array_analysis(np.array([0]))
            cpu_time = time.time() - start_time
            
            # 测试GPU
            gpu_time = None
            speedup = None
            
            try:
                config_gpu = config.copy()
                config_gpu['use_gpu'] = True
                analyzer_gpu = self.create_analyzer(config_gpu)
                
                if analyzer_gpu.use_gpu:
                    start_time = time.time()
                    results_gpu = analyzer_gpu.run_phased_array_analysis(np.array([0]))
                    gpu_time = time.time() - start_time
                    speedup = cpu_time / gpu_time
            except Exception as e:
                print(f"GPU测试失败: {e}")
            
            size_name = size['name']
            benchmark_results[size_name] = {
                'array_size': f"{size['Nt']}×{size['Nr']}",
                'cpu_time': cpu_time,
                'gpu_time': gpu_time,
                'speedup': speedup,
                'memory_usage': results_cpu['stap_data'].nbytes / (1024**2)  # MB
            }
        
        return benchmark_results


def test_basic_functionality():
    """测试基本功能"""
    print("测试1: 基本功能测试")
    print("=" * 50)
    
    # 创建接口
    interface = PhasedArrayInterface()
    
    # 快速分析
    results = interface.quick_analysis(
        beam_angles=[-20, -10, 0, 10, 20],
        Nt=16, Nr=4, n_clutter_patches=15
    )
    
    summary = results['summary']
    print(f"  仿真时间: {summary['simulation_time']:.2f}秒")
    print(f"  使用设备: {summary['device_used']}")
    print(f"  杂波片数: {summary['clutter_patches']}")
    print(f"  峰值多普勒: {summary['peak_doppler']:.1f} Hz")
    print(f"  主波束角度: {summary['main_beam_angle']:.1f}°")
    print(f"  波束宽度: {summary['beam_width']:.1f}°")
    print(f"  旁瓣电平: {summary['sidelobe_level']:.1f} dB")
    
    print("[OK] 基本功能测试完成\n")
    return results


def test_array_configurations():
    """测试不同阵列配置"""
    print("测试2: 阵列配置比较测试")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 定义不同配置
    configs = [
        {
            'name': '小型阵列',
            'Nt': 16, 'Nr': 4, 'd_t': 0.02, 'd_r': 0.02,
            'n_clutter_patches': 21
        },
        {
            'name': '中型阵列',
            'Nt': 32, 'Nr': 6, 'd_t': 0.015, 'd_r': 0.015,
            'n_clutter_patches': 31
        },
        {
            'name': '大型阵列',
            'Nt': 64, 'Nr': 8, 'd_t': 0.01, 'd_r': 0.01,
            'n_clutter_patches': 41
        }
    ]
    
    # 比较配置
    comparison = interface.compare_array_configurations(configs, beam_angles=[-15, 0, 15])
    
    print("配置比较结果:")
    print(f"{'配置':<10} {'规模':<8} {'时间(s)':<8} {'主波束(°)':<10} {'波束宽(°)':<10} {'旁瓣(dB)':<10}")
    print("-" * 70)
    
    for name, results in comparison.items():
        print(f"{name:<10} {results['array_size']:<8} {results['simulation_time']:<8.2f} "
              f"{results['main_beam_angle']:<10.1f} {results['beam_width']:<10.1f} "
              f"{results['sidelobe_level']:<10.1f}")
    
    print("[OK] 阵列配置比较测试完成\n")
    return comparison


def test_beam_scanning():
    """测试波束扫描"""
    print("测试3: 波束扫描测试")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 扫描波束角度
    scan_results = interface.scan_beam_angles(
        angle_range=(-30, 30),
        num_beams=9
    )
    
    print(f"扫描波束数: {len(scan_results['beam_angles'])}")
    print(f"角度范围: {scan_results['beam_angles'][0]}° 到 {scan_results['beam_angles'][-1]}°")
    print(f"最大响应角度: {np.mean(scan_results['peak_angles']):.1f}°")
    print(f"响应范围: {np.min(scan_results['peak_values']):.2e} 到 {np.max(scan_results['peak_values']):.2e}")
    
    # 绘制扫描结果
    plt.figure(figsize=(10, 6))
    
    plt.subplot(1, 2, 1)
    plt.plot(scan_results['beam_angles'], scan_results['spatial_response'], 'bo-')
    plt.xlabel('波束角度 (°)')
    plt.ylabel('响应强度')
    plt.title('空间响应分布')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(scan_results['beam_angles'], 20*np.log10(scan_results['spatial_response']), 'ro-')
    plt.xlabel('波束角度 (°)')
    plt.ylabel('响应强度 (dB)')
    plt.title('空间响应分布 (dB)')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("[OK] 波束扫描测试完成\n")
    return scan_results


def test_performance_benchmark():
    """测试性能基准"""
    print("测试4: 性能基准测试")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 性能测试
    benchmark = interface.performance_benchmark()
    
    print("性能测试结果:")
    print(f"{'规模':<10} {'CPU(s)':<8} {'GPU(s)':<8} {'加速比':<8} {'内存(MB)':<10}")
    print("-" * 50)
    
    for name, results in benchmark.items():
        cpu_time = results['cpu_time']
        gpu_time = results['gpu_time']
        speedup = results['speedup']
        memory = results['memory_usage']
        
        gpu_time_str = f"{gpu_time:.2f}" if gpu_time else "N/A"
        speedup_str = f"{speedup:.2f}x" if speedup else "N/A"
        
        print(f"{name:<10} {cpu_time:<8.2f} {gpu_time_str:<8} {speedup_str:<8} {memory:<10.1f}")
    
    print("[OK] 性能基准测试完成\n")
    return benchmark


def test_advanced_features():
    """测试高级功能"""
    print("测试5: 高级功能测试")
    print("=" * 50)
    
    interface = PhasedArrayInterface()
    
    # 测试不同杂波模型
    print("测试不同杂波模型...")
    
    clutter_models = ['morchin', 'sea']
    model_results = {}
    
    for model in clutter_models:
        results = interface.quick_analysis(
            clutter_model=model,
            n_clutter_patches=21,
            Nt=16, Nr=4
        )
        
        analysis = results['detailed']['clutter_analysis']
        model_results[model] = {
            'peak_doppler': analysis['peak_doppler_freq'],
            'clutter_power': analysis['total_clutter_power'],
            'cnr': analysis['clutter_to_noise_ratio']
        }
        
        print(f"  {model}: 峰值多普勒={model_results[model]['peak_doppler']:.1f}Hz, "
              f"杂波功率={model_results[model]['clutter_power']:.2e}, "
              f"CNR={model_results[model]['cnr']:.1f}dB")
    
    # 测试不同阵元间距
    print("\n测试不同阵元间距...")
    
    spacings = [0.01, 0.015, 0.02]  # 米
    spacing_results = {}
    
    for spacing in spacings:
        results = interface.quick_analysis(
            d_t=spacing, d_r=spacing,
            n_clutter_patches=15,
            Nt=16, Nr=4
        )
        
        analysis = results['detailed']['clutter_analysis']
        pattern = analysis['array_pattern']
        
        spacing_results[f"{spacing*100:.1f}cm"] = {
            'beam_width': pattern['beam_width'],
            'sidelobe_level': pattern['sidelobe_level']
        }
        
        print(f"  {spacing*100:.1f}cm: 波束宽度={spacing_results[f'{spacing*100:.1f}cm']['beam_width']:.1f}°, "
              f"旁瓣电平={spacing_results[f'{spacing*100:.1f}cm']['sidelobe_level']:.1f}dB")
    
    print("[OK] 高级功能测试完成\n")
    return {'clutter_models': model_results, 'spacings': spacing_results}


def main():
    """主测试函数"""
    print("相控阵杂波分析器 - 接口测试")
    print("提供完整的API接口和测试用例")
    print("=" * 60)
    
    all_results = {}
    
    try:
        # 运行所有测试
        all_results['basic'] = test_basic_functionality()
        all_results['configurations'] = test_array_configurations()
        all_results['scanning'] = test_beam_scanning()
        all_results['performance'] = test_performance_benchmark()
        all_results['advanced'] = test_advanced_features()
        
        print("=" * 60)
        print("🎉 所有测试完成！")
        print("\n接口使用总结:")
        print("1. ✅ 快速分析接口 - interface.quick_analysis()")
        print("2. ✅ 配置比较接口 - interface.compare_array_configurations()")
        print("3. ✅ 波束扫描接口 - interface.scan_beam_angles()")
        print("4. ✅ 性能基准接口 - interface.performance_benchmark()")
        print("5. ✅ 高级功能测试 - 杂波模型、阵元间距等")
        
        print("\n调用示例:")
        print("```python")
        print("from phased_array_interface import PhasedArrayInterface")
        print("")
        print("# 创建接口")
        print("interface = PhasedArrayInterface()")
        print("")
        print("# 快速分析")
        print("results = interface.quick_analysis(")
        print("    beam_angles=[-20, -10, 0, 10, 20],")
        print("    Nt=32, Nr=6,")
        print("    clutter_model='morchin'")
        print(")")
        print("")
        print("# 查看结果")
        print("summary = results['summary']")
        print("print(f'仿真时间: {summary[\"simulation_time\"]:.2f}秒')")
        print("```")
        
        print("=" * 60)
        
        return all_results
        
    except Exception as e:
        print(f"❌ 测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    results = main()