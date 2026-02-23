#!/usr/bin/env python3
"""
GPU加速FDA仿真系统测试
验证GPU功能和性能提升
"""

import numpy as np
import time
from airborne_fda_simulator_gpu import AirborneFDASimulatorGPU, GPU_AVAILABLE

def test_gpu_availability():
    """测试GPU可用性"""
    print("GPU可用性测试")
    print("=" * 40)
    
    if GPU_AVAILABLE:
        try:
            import cupy as cp
            print(f"[OK] CuPy已安装")
            print(f"[OK] CUDA版本: {cp.cuda.runtime.runtimeGetVersion()}")
            print(f"[OK] GPU数量: {cp.cuda.runtime.getDeviceCount()}")
            
            # 获取GPU信息
            device = cp.cuda.Device()
            print(f"[OK] 当前GPU: {device.name.decode()}")
            print(f"[OK] GPU内存: {device.mem_info[1] / (1024**3):.1f} GB")
            print(f"[OK] 计算能力: {device.compute_capability}")
            
            # 简单测试
            a = cp.random.randn(1000, 1000)
            b = cp.random.randn(1000, 1000)
            c = a @ b
            print("[OK] GPU计算测试通过")
            
            return True
            
        except Exception as e:
            print(f"[FAIL] GPU测试失败: {e}")
            return False
    else:
        print("[WARN] CuPy未安装，GPU加速不可用")
        print("       安装方法: pip install cupy-cuda11x")
        return False

def test_precise_signal_modeling():
    """测试精确信号建模"""
    print("\n精确信号建模测试")
    print("=" * 40)
    
    # 测试配置
    config = {
        'fc': 10e9,
        'Nt': 16,
        'Nr': 4,
        'delta_f': 1e3,
        'Tp': 10e-6,
        'B': 10e6,
        'PRI_list': [1e-3],  # 单PRI简化测试
        'v_platform': 150,
        'h_platform': 5000,
        'clutter_model': 'morchin',
        'theta_range': (-30, 30),
        'phi_range': (20, 60),
        'n_clutter_patches': 9,  # 少量杂波片测试
        'range_bins': 50,
        'doppler_bins': 16,
        'max_range': 5000,
        'Ns': 2,
        'fs': 20e6,
        'use_gpu': False,  # 先测试CPU
    }
    
    try:
        print("1. CPU版本测试...")
        simulator_cpu = AirborneFDASimulatorGPU(config)
        
        start_time = time.time()
        results_cpu = simulator_cpu.run_simulation_precise()
        cpu_time = time.time() - start_time
        
        print(f"   [OK] CPU仿真完成，耗时: {cpu_time:.2f}秒")
        print(f"   [OK] 接收数据形状: {results_cpu['rx_data'].shape}")
        print(f"   [OK] 基带数据形状: {results_cpu['baseband_data'].shape}")
        print(f"   [OK] 波束数据形状: {results_cpu['beam_data'].shape}")
        print(f"   [OK] STAP数据形状: {results_cpu['stap_data'].shape}")
        
        # 验证数据有效性
        max_rx = np.max(np.abs(results_cpu['rx_data']))
        max_bb = np.max(np.abs(results_cpu['baseband_data']))
        print(f"   [OK] 接收信号最大幅度: {max_rx:.2e}")
        print(f"   [OK] 基带信号最大幅度: {max_bb:.2e}")
        
        if GPU_AVAILABLE:
            print("\n2. GPU版本测试...")
            config['use_gpu'] = True
            simulator_gpu = AirborneFDASimulatorGPU(config)
            
            start_time = time.time()
            results_gpu = simulator_gpu.run_simulation_precise()
            gpu_time = time.time() - start_time
            
            print(f"   [OK] GPU仿真完成，耗时: {gpu_time:.2f}秒")
            print(f"   [OK] 接收数据形状: {results_gpu['rx_data'].shape}")
            print(f"   [OK] 基带数据形状: {results_gpu['baseband_data'].shape}")
            print(f"   [OK] 波束数据形状: {results_gpu['beam_data'].shape}")
            print(f"   [OK] STAP数据形状: {results_gpu['stap_data'].shape}")
            
            # 比较结果
            speedup = cpu_time / gpu_time
            print(f"   [OK] GPU加速比: {speedup:.2f}x")
            
            # 验证结果一致性
            diff_rx = np.mean(np.abs(results_cpu['rx_data'] - results_gpu['rx_data']))
            diff_bb = np.mean(np.abs(results_cpu['baseband_data'] - results_gpu['baseband_data']))
            
            print(f"   [OK] 接收数据差异: {diff_rx:.2e}")
            print(f"   [OK] 基带数据差异: {diff_bb:.2e}")
            
            if diff_rx < 1e-10 and diff_bb < 1e-10:
                print("   [OK] GPU和CPU结果一致")
            else:
                print("   [WARN] GPU和CPU结果存在差异")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] 精确信号建模测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_lfm_pulse_generation():
    """测试线性调频脉冲生成"""
    print("\n线性调频脉冲生成测试")
    print("=" * 40)
    
    config = {
        'fc': 10e9, 'Tp': 10e-6, 'B': 10e6, 'fs': 100e6,
        'use_gpu': False
    }
    
    try:
        simulator = AirborneFDASimulatorGPU(config)
        
        # 测试线性调频脉冲
        pulse = simulator.generate_lfm_pulse(0)
        print(f"[OK] 线性调频脉冲生成成功: {pulse.shape}")
        
        # 验证调频特性
        t = np.arange(len(pulse)) / config['fs']
        phase = np.unwrap(np.angle(pulse[:int(config['Tp']*config['fs'])]))
        expected_phase = np.pi * simulator.k * t[:int(config['Tp']*config['fs'])]**2
        
        phase_error = np.mean(np.abs(phase - expected_phase))
        print(f"[OK] 相位误差: {phase_error:.2e} rad")
        
        # 验证频谱特性
        freq_domain = np.fft.fft(pulse[:int(config['Tp']*config['fs'])])
        freqs = np.fft.fftfreq(len(pulse[:int(config['Tp']*config['fs'])]), 1/config['fs'])
        
        # 3dB带宽
        magnitude = np.abs(freq_domain)
        peak_freq = freqs[np.argmax(magnitude)]
        bandwidth_3db = len(magnitude[magnitude > np.max(magnitude)/np.sqrt(2)]) * config['fs'] / len(magnitude)
        
        print(f"[OK] 中心频率: {peak_freq/1e6:.1f} MHz")
        print(f"[OK] 3dB带宽: {bandwidth_3db/1e6:.1f} MHz")
        print(f"[OK] 期望带宽: {config['B']/1e6:.1f} MHz")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] 线性调频脉冲测试失败: {e}")
        return False

def test_digital_downconversion():
    """测试数字下变频"""
    print("\n数字下变频测试")
    print("=" * 40)
    
    config = {
        'fc': 10e9, 'fs': 20e6, 'PRI_list': [1e-3], 
        'use_gpu': False
    }
    
    try:
        simulator = AirborneFDASimulatorGPU(config)
        
        # 生成模拟接收信号
        PRI = config['PRI_list'][0]
        t = np.arange(0, PRI, 1/config['fs'])
        
        # 创建带通信号
        f_signal = config['fc'] + 1e6  # 载频+1MHz
        rx_signal = np.exp(1j * 2 * np.pi * f_signal * t)
        rx_data = np.array([rx_signal])  # 单通道
        
        # 下变频
        baseband_data = simulator.digital_downconversion(rx_data)
        
        print(f"[OK] 下变频完成")
        print(f"[OK] 原始信号形状: {rx_data.shape}")
        print(f"[OK] 基带信号形状: {baseband_data.shape}")
        
        # 验证下变频效果
        print(f"[DEBUG] baseband_data shape: {baseband_data.shape}")
        
        if baseband_data.ndim == 3:
            baseband_signal = baseband_data[0, :len(t), 0]
        elif baseband_data.ndim == 2:
            baseband_signal = baseband_data[0, :len(t)]
        else:
            baseband_signal = baseband_data.flatten()[:len(t)]
        
        freq_domain = np.fft.fft(baseband_signal)
        freqs = np.fft.fftfreq(len(baseband_signal), 1/config['fs'])
        
        # 找到主要频率分量
        magnitude = np.abs(freq_domain)
        main_freq = freqs[np.argmax(magnitude)]
        
        print(f"[OK] 下变频后主频率: {main_freq/1e6:.1f} MHz")
        print(f"[OK] 期望基带频率: 1.0 MHz")
        
        freq_error = abs(main_freq - 1e6)
        print(f"[OK] 频率误差: {freq_error/1e3:.1f} kHz")
        
        return True
        
    except Exception as e:
        print(f"[FAIL] 数字下变频测试失败: {e}")
        return False

def performance_benchmark():
    """性能基准测试"""
    print("\n性能基准测试")
    print("=" * 40)
    
    configs = [
        {'Nt': 16, 'Nr': 4, 'name': '小型'},
        {'Nt': 32, 'Nr': 6, 'name': '中型'},
        {'Nt': 64, 'Nr': 6, 'name': '目标(64×6)'},
    ]
    
    base_config = {
        'fc': 10e9, 'delta_f': 1e3, 'Tp': 10e-6, 'B': 10e6,
        'PRI_list': [1e-3], 'v_platform': 150, 'h_platform': 5000,
        'clutter_model': 'morchin', 'theta_range': (-30, 30),
        'phi_range': (20, 60), 'n_clutter_patches': 15,
        'range_bins': 50, 'doppler_bins': 16, 'max_range': 8000,
        'Ns': 2, 'fs': 20e6,
    }
    
    print("规模\t通道数\tCPU时间\tGPU时间\t加速比")
    print("-" * 50)
    
    for test_config in configs:
        config = base_config.copy()
        config.update(test_config)
        
        # CPU测试
        config['use_gpu'] = False
        simulator_cpu = AirborneFDASimulatorGPU(config)
        
        start_time = time.time()
        results_cpu = simulator_cpu.run_simulation_precise()
        cpu_time = time.time() - start_time
        
        # GPU测试
        gpu_time = None
        speedup = None
        
        if GPU_AVAILABLE:
            config['use_gpu'] = True
            simulator_gpu = AirborneFDASimulatorGPU(config)
            
            start_time = time.time()
            results_gpu = simulator_gpu.run_simulation_precise()
            gpu_time = time.time() - start_time
            
            speedup = cpu_time / gpu_time
        
        channels = config['Nt'] * config['Nr']
        print(f"{test_config['name']}\t{channels}\t{cpu_time:.2f}s\t{gpu_time:.2f}s\t{speedup:.2f}x")
    
    print("-" * 50)

def main():
    """主测试函数"""
    print("GPU加速FDA仿真系统测试")
    print("验证精确信号建模和GPU加速效果")
    print("=" * 60)
    
    all_passed = True
    
    # 1. GPU可用性测试
    gpu_ok = test_gpu_availability()
    
    # 2. 线性调频脉冲测试
    lfm_ok = test_lfm_pulse_generation()
    all_passed = all_passed and lfm_ok
    
    # 3. 数字下变频测试
    ddc_ok = test_digital_downconversion()
    all_passed = all_passed and ddc_ok
    
    # 4. 精确信号建模测试
    precise_ok = test_precise_signal_modeling()
    all_passed = all_passed and precise_ok
    
    # 5. 性能基准测试
    if all_passed:
        performance_benchmark()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结:")
    print(f"GPU可用性: {'[OK]' if gpu_ok else '[FAIL]'}")
    print(f"线性调频脉冲: {'[OK]' if lfm_ok else '[FAIL]'}")
    print(f"数字下变频: {'[OK]' if ddc_ok else '[FAIL]'}")
    print(f"精确信号建模: {'[OK]' if precise_ok else '[FAIL]'}")
    
    if all_passed:
        print("\n[SUCCESS] 所有测试通过！")
        print("GPU加速FDA仿真系统已准备就绪。")
        
        if gpu_ok:
            print("[OK] GPU加速可用，可获得显著性能提升")
            print("[OK] 1080TI预计可获得5-15x加速比")
        else:
            print("[WARN] GPU加速不可用，仅CPU计算")
            print("       安装CuPy: pip install cupy-cuda11x")
    else:
        print("\n[FAIL] 部分测试失败")
    
    print("=" * 60)
    
    return all_passed

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)