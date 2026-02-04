#!/usr/bin/env python3
"""
FDA仿真系统测试脚本
验证所有组件的功能和性能
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

def test_imports():
    """测试所有必要的导入"""
    print("测试依赖包导入...")
    
    try:
        import numpy as np
        print("[OK] NumPy导入成功")
    except ImportError:
        print("[FAIL] NumPy导入失败，请安装：pip install numpy")
        return False
    
    try:
        import scipy
        print("[OK] SciPy导入成功")
    except ImportError:
        print("[FAIL] SciPy导入失败，请安装：pip install scipy")
        return False
    
    try:
        import matplotlib.pyplot as plt
        print("[OK] Matplotlib导入成功")
    except ImportError:
        print("[FAIL] Matplotlib导入失败，请安装：pip install matplotlib")
        return False
    
    # 测试可选依赖
    try:
        import numba
        print("[OK] Numba导入成功（可选加速）")
    except ImportError:
        print("[WARN] Numba未安装，将使用标准实现")
    
    return True

def test_fda_simulator():
    """测试FDA仿真器基本功能"""
    print("\n测试FDA仿真器...")
    
    try:
        from airborne_fda_clutter_simulator import AirborneFDASimulator
        
        # 小规模测试配置
        config = {
            'fc': 10e9,
            'Nt': 8,                   # 减小规模以提高测试速度
            'Nr': 2,
            'delta_f': 1e3,
            'Tp': 10e-6,
            'B': 10e6,
            'PRI_list': [1e-3, 1.1e-3],  # 减少PRI数量
            'v_platform': 150,
            'h_platform': 5000,
            'clutter_model': 'morchin',
            'theta_range': (-30, 30),
            'phi_range': (20, 60),
            'n_clutter_patches': 9,    # 减少杂波片
            'range_bins': 50,
            'doppler_bins': 16,
            'max_range': 5000,
            'Ns': 2,
            'fs': 20e6,
        }
        
        # 创建仿真器
        simulator = AirborneFDASimulator(config)
        print("[OK] FDA仿真器创建成功")
        
        # 测试发射信号生成
        tx_signal = simulator.generate_transmit_signal(0)
        print(f"[OK] 发射信号生成成功，形状: {tx_signal.shape}")
        
        # 测试杂波片生成
        clutter_patches = simulator.generate_clutter_patches()
        print(f"[OK] 杂波片生成成功，数量: {len(clutter_patches)}")
        
        # 测试导向矢量计算
        sv_tx, sv_rx = simulator.compute_steering_vectors(0, 45)
        print(f"[OK] 导向矢量计算成功，发射: {sv_tx.shape}, 接收: {sv_rx.shape}")
        
        # 运行完整仿真
        beam_angles = np.array([0])
        results = simulator.run_simulation(beam_angles)
        print("[OK] 完整仿真运行成功")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] FDA仿真器测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_performance_benchmark():
    """测试性能基准"""
    print("\n测试性能基准...")
    
    try:
        # 测试简化版基准
        from fda_performance_benchmark_simple import FDAPerformanceBenchmarkSimple
        
        benchmark = FDAPerformanceBenchmarkSimple()
        
        # 运行小规模测试
        benchmark.test_configs = [
            {'Nt': 4, 'Nr': 2, 'name': '微型'},
            {'Nt': 8, 'Nr': 2, 'name': '小型'},
        ]
        
        results = benchmark.run_benchmark()
        print("[OK] 性能基准测试完成")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] 性能基准测试失败: {e}")
        return False

def test_demo():
    """测试演示程序"""
    print("\n测试演示程序...")
    
    try:
        # 测试演示程序的导入
        import fda_demo
        print("[OK] 演示程序导入成功")
        
        # 不运行完整演示以节省时间
        print("[OK] 演示程序结构验证成功")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] 演示程序测试失败: {e}")
        return False

def test_configuration_examples():
    """测试不同配置示例"""
    print("\n测试配置示例...")
    
    try:
        from airborne_fda_clutter_simulator import AirborneFDASimulator
        
        # 测试不同规模的配置
        configs = [
            {
                'name': '最小配置',
                'config': {
                    'Nt': 4, 'Nr': 2, 'n_clutter_patches': 5,
                    'range_bins': 20, 'doppler_bins': 8, 'max_range': 2000
                }
            },
            {
                'name': '中等配置',
                'config': {
                    'Nt': 16, 'Nr': 4, 'n_clutter_patches': 15,
                    'range_bins': 50, 'doppler_bins': 16, 'max_range': 8000
                }
            }
        ]
        
        for test_case in configs:
            print(f"  测试{test_case['name']}...")
            
            # 基础配置
            base_config = {
                'fc': 10e9, 'delta_f': 1e3, 'Tp': 10e-6, 'B': 10e6,
                'PRI_list': [1e-3, 1.1e-3], 'v_platform': 150, 'h_platform': 5000,
                'clutter_model': 'morchin', 'theta_range': (-30, 30),
                'phi_range': (20, 60), 'Ns': 2, 'fs': 20e6,
            }
            
            # 合并配置
            config = base_config.copy()
            config.update(test_case['config'])
            
            # 创建仿真器并快速测试
            simulator = AirborneFDASimulator(config)
            beam_angles = np.array([0])
            results = simulator.run_simulation(beam_angles)
            
            print(f"    [OK] {test_case['name']}测试成功")
        
        print("[OK] 所有配置示例测试通过")
        return True
        
    except Exception as e:
        print(f"[FAIL] 配置示例测试失败: {e}")
        return False

def check_system_requirements():
    """检查系统要求"""
    print("\n检查系统要求...")
    
    # 检查Python版本
    python_version = sys.version_info
    if python_version >= (3, 7):
        print(f"[OK] Python版本: {python_version.major}.{python_version.minor}.{python_version.micro}")
    else:
        print(f"[WARN] Python版本较低: {python_version.major}.{python_version.minor}.{python_version.micro}，建议3.7+")
    
    # 检查内存（估算）
    try:
        import psutil
        memory = psutil.virtual_memory()
        available_gb = memory.available / (1024**3)
        print(f"[OK] 可用内存: {available_gb:.1f} GB")
        
        if available_gb < 1:
            print("[WARN] 可用内存较少，大规模仿真可能受限")
        elif available_gb < 4:
            print("[WARN] 可用内存中等，建议优化参数设置")
        else:
            print("[OK] 内存充足，支持大规模仿真")
            
    except ImportError:
        print("[WARN] 无法检查内存信息（psutil未安装）")
    
    # 检查CPU核心数
    cpu_count = os.cpu_count()
    if cpu_count:
        print(f"[OK] CPU核心数: {cpu_count}")
        if cpu_count >= 4:
            print("[OK] 支持并行处理")
        else:
            print("[WARN] CPU核心数较少，并行处理效果有限")
    
    return True

def generate_test_report():
    """生成测试报告"""
    print("\n" + "="*60)
    print("FDA仿真系统测试报告")
    print("="*60)
    
    # 运行所有测试
    tests = [
        ("依赖包导入", test_imports),
        ("系统要求", check_system_requirements),
        ("FDA仿真器", test_fda_simulator),
        ("性能基准", test_performance_benchmark),
        ("演示程序", test_demo),
        ("配置示例", test_configuration_examples),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            if test_func():
                passed += 1
                print(f"[OK] {test_name}测试通过")
            else:
                print(f"[FAIL] {test_name}测试失败")
        except Exception as e:
            print(f"[FAIL] {test_name}测试异常: {e}")
    
    # 总结
    print(f"\n{'='*60}")
    print(f"测试总结: {passed}/{total} 项测试通过")
    
    if passed == total:
        print("SUCCESS: 所有测试通过！系统准备就绪。")
        print("\n您可以开始使用FDA仿真系统：")
        print("  python fda_demo.py  # 运行演示")
        print("  python fda_performance_benchmark_simple.py  # 性能测试")
    else:
        print("WARNING: 部分测试未通过，请检查上述错误信息。")
        print("建议：")
        print("  1. 确保所有依赖包正确安装")
        print("  2. 检查Python版本和系统资源")
        print("  3. 查看详细错误信息并修复问题")
    
    print("="*60)
    
    return passed == total

def main():
    """主测试函数"""
    print("FDA仿真系统 - 完整测试")
    print("测试所有组件的功能和性能")
    print("="*60)
    
    success = generate_test_report()
    
    if success:
        print("\nSYSTEM READY: 系统测试完成，可以开始使用！")
    else:
        print("\nERROR: 系统测试发现问题，请修复后重试。")
    
    return success

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)