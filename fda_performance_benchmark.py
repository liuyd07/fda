import numpy as np
import time
import matplotlib.pyplot as plt
from numba import jit, prange
import multiprocessing as mp

class FDAPerformanceBenchmark:
    """FDA仿真性能基准测试"""
    
    def __init__(self):
        self.test_configs = [
            {'Nt': 32, 'Nr': 4, 'name': '小型系统'},
            {'Nt': 64, 'Nr': 6, 'name': '中型系统'}, 
            {'Nt': 128, 'Nr': 8, 'name': '大型系统'},
            {'Nt': 256, 'Nr': 12, 'name': '超大型系统'},
        ]
        
    def numpy_implementation(self, Nt, Nr, iterations=10):
        """纯NumPy实现"""
        times = []
        
        for _ in range(iterations):
            start_time = time.time()
            
            # 模拟信号生成
            tx_signals = np.random.randn(Nt, 1000) + 1j * np.random.randn(Nt, 1000)
            rx_signals = np.random.randn(Nr, 1000) + 1j * np.random.randn(Nr, 1000)
            
            # 模拟STAP处理
            cov_matrix = np.zeros((Nt*Nr, Nt*Nr), dtype=complex)
            x_data = np.random.randn(Nt*Nr, 100) + 1j * np.random.randn(Nt*Nr, 100)
            
            for i in range(100):
                cov_matrix += x_data[:, i:i+1] @ x_data[:, i:i+1].conj().T
                
            # 矩阵求逆
            inv_cov = np.linalg.inv(cov_matrix + 0.01*np.eye(Nt*Nr))
            
            # 波束形成
            steering_vector = np.exp(1j * 2 * np.pi * np.random.randn(Nt*Nr))
            weights = inv_cov @ steering_vector
            
            output = weights.conj().T @ x_data
            
            end_time = time.time()
            times.append(end_time - start_time)
            
        return np.mean(times), np.std(times)
    
    @staticmethod
    @jit(nopython=True, parallel=True)
    def numba_stap_core(Nt, Nr, x_data_real, x_data_imag):
        """Numba加速的STAP核心计算"""
        N = Nt * Nr
        cov_matrix_real = np.zeros((N, N))
        cov_matrix_imag = np.zeros((N, N))
        
        # 并行计算协方差矩阵
        for i in prange(x_data_real.shape[1]):
            x_real = x_data_real[:, i]
            x_imag = x_data_imag[:, i]
            
            for j in range(N):
                for k in range(N):
                    cov_matrix_real[j, k] += x_real[j] * x_real[k] + x_imag[j] * x_imag[k]
                    cov_matrix_imag[j, k] += x_imag[j] * x_real[k] - x_real[j] * x_imag[k]
        
        return cov_matrix_real, cov_matrix_imag
    
    def numba_implementation(self, Nt, Nr, iterations=10):
        """Numba加速实现"""
        times = []
        
        for _ in range(iterations):
            start_time = time.time()
            
            # 准备数据
            x_data = np.random.randn(Nt*Nr, 100) + 1j * np.random.randn(Nt*Nr, 100)
            x_data_real = x_data.real
            x_data_imag = x_data.imag
            
            # Numba加速计算
            cov_real, cov_imag = self.numba_stap_core(Nt, Nr, x_data_real, x_data_imag)
            cov_matrix = cov_real + 1j * cov_imag
            
            # 添加对角加载
            np.fill_diagonal(cov_matrix, cov_matrix.diagonal() + 0.01)
            
            end_time = time.time()
            times.append(end_time - start_time)
            
        return np.mean(times), np.std(times)
    
    def vectorized_implementation(self, Nt, Nr, iterations=10):
        """向量化实现"""
        times = []
        
        for _ in range(iterations):
            start_time = time.time()
            
            # 完全向量化的协方差矩阵计算
            x_data = np.random.randn(Nt*Nr, 100, 2)  # 最后维度为[real, imag]
            
            # 使用einsum进行高效矩阵运算
            cov_real = np.einsum('ij,ik->jk', x_data[:,:,0], x_data[:,:,0]) + \
                      np.einsum('ij,ik->jk', x_data[:,:,1], x_data[:,:,1])
            cov_imag = np.einsum('ij,ik->jk', x_data[:,:,1], x_data[:,:,0]) - \
                      np.einsum('ij,ik->jk', x_data[:,:,0], x_data[:,:,1])
            
            cov_matrix = cov_real + 1j * cov_imag + 0.01 * np.eye(Nt*Nr)
            
            # Cholesky分解求逆（比直接求逆更快）
            L = np.linalg.cholesky(cov_matrix)
            inv_cov = np.linalg.inv(L).conj().T @ np.linalg.inv(L)
            
            end_time = time.time()
            times.append(end_time - start_time)
            
        return np.mean(times), np.std(times)
    
    def run_benchmark(self):
        """运行性能基准测试"""
        results = {
            'configs': [],
            'numpy_times': [],
            'numba_times': [],
            'vectorized_times': [],
            'numpy_speedup': [],
            'numba_speedup': [],
            'vectorized_speedup': []
        }
        
        baseline_time = None
        
        for config in self.test_configs:
            Nt, Nr = config['Nt'], config['Nr']
            name = config['name']
            
            print(f"\n测试配置: {name} ({Nt}×{Nr} = {Nt*Nr} 通道)")
            
            # NumPy实现
            np_time, np_std = self.numpy_implementation(Nt, Nr)
            print(f"NumPy实现: {np_time:.4f}±{np_std:.4f}秒")
            
            # Numba实现  
            nb_time, nb_std = self.numba_implementation(Nt, Nr)
            print(f"Numba实现: {nb_time:.4f}±{nb_std:.4f}秒")
            
            # 向量化实现
            vec_time, vec_std = self.vectorized_implementation(Nt, Nr)
            print(f"向量化实现: {vec_time:.4f}±{vec_std:.4f}秒")
            
            # 计算加速比
            if baseline_time is None:
                baseline_time = np_time
                
            results['configs'].append(name)
            results['numpy_times'].append(np_time)
            results['numba_times'].append(nb_time)
            results['vectorized_times'].append(vec_time)
            results['numpy_speedup'].append(baseline_time / np_time)
            results['numba_speedup'].append(baseline_time / nb_time)
            results['vectorized_speedup'].append(baseline_time / vec_time)
            
            print(f"Numba加速比: {np_time/nb_time:.2f}x")
            print(f"向量化加速比: {np_time/vec_time:.2f}x")
        
        return results
    
    def plot_benchmark_results(self, results):
        """绘制基准测试结果"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 时间对比
        x = np.arange(len(results['configs']))
        width = 0.25
        
        ax1.bar(x - width, results['numpy_times'], width, label='NumPy', color='blue', alpha=0.7)
        ax1.bar(x, results['numba_times'], width, label='Numba', color='red', alpha=0.7)
        ax1.bar(x + width, results['vectorized_times'], width, label='向量化', color='green', alpha=0.7)
        
        ax1.set_xlabel('系统配置')
        ax1.set_ylabel('计算时间 (秒)')
        ax1.set_title('不同实现方式的计算时间对比')
        ax1.set_xticks(x)
        ax1.set_xticklabels(results['configs'], rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 加速比对比
        ax2.bar(x - width, results['numpy_speedup'], width, label='NumPy', color='blue', alpha=0.7)
        ax2.bar(x, results['numba_speedup'], width, label='Numba', color='red', alpha=0.7)
        ax2.bar(x + width, results['vectorized_speedup'], width, label='向量化', color='green', alpha=0.7)
        
        ax2.set_xlabel('系统配置')
        ax2.set_ylabel('加速比')
        ax2.set_title('不同实现方式的加速比对比')
        ax2.set_xticks(x)
        ax2.set_xticklabels(results['configs'], rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        # 内存效率分析
        self.analyze_memory_efficiency(results)
    
    def analyze_memory_efficiency(self, results):
        """分析内存效率"""
        print("\n=== 内存效率分析 ===")
        
        for i, config in enumerate(results['configs']):
            Nt, Nr = self.test_configs[i]['Nt'], self.test_configs[i]['Nr']
            total_channels = Nt * Nr
            
            # 估算内存需求
            single_complex_size = 16  # bytes (complex128)
            
            # STAP协方差矩阵内存
            cov_memory = total_channels**2 * single_complex_size / (1024**2)  # MB
            
            # 数据矩阵内存 (假设100个距离单元，256个脉冲)
            data_memory = total_channels * 100 * 256 * single_complex_size / (1024**2)  # MB
            
            total_memory = cov_memory + data_memory
            
            print(f"\n{config} ({total_channels} 通道):")
            print(f"  协方差矩阵内存: {cov_memory:.2f} MB")
            print(f"  数据矩阵内存: {data_memory:.2f} MB")
            print(f"  总内存需求: {total_memory:.2f} MB")
            
            if total_memory > 1000:  # 1GB
                print(f"  ⚠️  内存需求较高，建议分块处理")
            elif total_memory > 500:
                print(f"  ⚠️  内存需求中等，注意内存管理")
            else:
                print(f"  ✓ 内存需求合理")


class OptimizedFDAProcessor:
    """优化的FDA处理器"""
    
    def __init__(self, config):
        self.config = config
        self.Nt = config['Nt']
        self.Nr = config['Nr']
        self.total_channels = self.Nt * self.Nr
        
        # 分块处理参数
        self.chunk_size = config.get('chunk_size', 50)  # 距离分块大小
        
    def chunked_stap_processing(self, data):
        """分块STAP处理，降低内存需求"""
        n_range = data.shape[-1]
        output = np.zeros((n_range, self.config.get('doppler_bins', 256)), dtype=complex)
        
        # 分块处理
        for chunk_start in range(0, n_range, self.chunk_size):
            chunk_end = min(chunk_start + self.chunk_size, n_range)
            chunk_data = data[:, :, chunk_start:chunk_end]
            
            # 处理当前块
            chunk_output = self._process_chunk(chunk_data)
            
            # 存储结果
            actual_chunk_size = chunk_end - chunk_start
            output[chunk_start:chunk_end, :chunk_output.shape[1]] = chunk_output[:actual_chunk_size]
            
        return output
    
    def _process_chunk(self, chunk_data):
        """处理单个数据块"""
        chunk_size = chunk_data.shape[-1]
        doppler_bins = self.config.get('doppler_bins', 256)
        
        # 简化的块处理逻辑
        chunk_output = np.zeros((chunk_size, doppler_bins), dtype=complex)
        
        for i in range(chunk_size):
            # 使用更高效的矩阵运算
            x = chunk_data[:, :, i].reshape(-1, 1)
            
            # 快速协方差估计
            Rxx = x @ x.conj().T + 0.01 * np.eye(self.total_channels)
            
            # 计算输出
            s = np.ones((self.total_channels, 1))
            w = np.linalg.solve(Rxx, s)
            chunk_output[i, 0] = np.conj(w.T) @ x
            
        return chunk_output
    
    def parallel_stap_processing(self, data, n_workers=None):
        """并行STAP处理"""
        if n_workers is None:
            n_workers = mp.cpu_count() - 1
            
        n_range = data.shape[-1]
        
        # 将数据分割给不同进程
        chunk_indices = np.array_split(np.arange(n_range), n_workers)
        
        # 创建进程池
        with mp.Pool(n_workers) as pool:
            results = pool.map(self._worker_process, [(data, indices) for indices in chunk_indices])
            
        # 合并结果
        output = np.zeros((n_range, self.config.get('doppler_bins', 256)), dtype=complex)
        for result, indices in zip(results, chunk_indices):
            output[indices] = result
            
        return output
    
    @staticmethod
    def _worker_process(args):
        """工作进程函数"""
        data, indices = args
        processor = OptimizedFDAProcessor({'Nt': 64, 'Nr': 6, 'doppler_bins': 256})
        
        result = np.zeros((len(indices), 256), dtype=complex)
        for i, idx in enumerate(indices):
            x = data[:, :, idx].reshape(-1, 1)
            Rxx = x @ x.conj().T + 0.01 * np.eye(384)
            s = np.ones((384, 1))
            w = np.linalg.solve(Rxx, s)
            result[i, 0] = np.conj(w.T) @ x
            
        return result


def run_performance_analysis():
    """运行性能分析"""
    print("=== FDA仿真性能基准测试 ===")
    
    # 创建基准测试实例
    benchmark = FDAPerformanceBenchmark()
    
    # 运行基准测试
    results = benchmark.run_benchmark()
    
    # 绘制结果
    benchmark.plot_benchmark_results(results)
    
    # 测试优化处理器
    print("\n=== 测试优化处理器 ===")
    config = {'Nt': 64, 'Nr': 6, 'chunk_size': 50, 'doppler_bins': 256}
    processor = OptimizedFDAProcessor(config)
    
    # 生成测试数据
    test_data = np.random.randn(384, 100, 4) + 1j * np.random.randn(384, 100, 4)
    
    # 分块处理测试
    start_time = time.time()
    chunked_result = processor.chunked_stap_processing(test_data)
    chunked_time = time.time() - start_time
    print(f"分块处理时间: {chunked_time:.4f}秒")
    
    return results


if __name__ == "__main__":
    results = run_performance_analysis()