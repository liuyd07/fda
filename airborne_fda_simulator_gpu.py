import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.constants import c, pi
from typing import Tuple, Dict, Optional
import time
import warnings
warnings.filterwarnings('ignore')

# GPU加速支持
try:
    import cupy as cp
    import cupyx.scipy.fft as cufft
    GPU_AVAILABLE = True
    print("[GPU] GPU加速已启用 (CuPy)")
except ImportError:
    print("[GPU] GPU加速未安装，使用CPU计算")
    print("      安装方法: pip install cupy-cuda11x")
    GPU_AVAILABLE = False

class AirborneFDASimulatorGPU:
    """
    机载频控阵杂波仿真器 - GPU加速版本
    支持精确的发射-杂波片-接收通道建模和GPU加速
    """
    
    def __init__(self, config: Dict):
        """
        初始化仿真器参数
        
        Args:
            config: 仿真配置字典
        """
        # 基本参数
        self.fc = config.get('fc', 10e9)  # 载频 10GHz
        self.lambda0 = c / self.fc  # 波长
        self.c = c  # 光速
        self.use_gpu = config.get('use_gpu', GPU_AVAILABLE)  # GPU开关
        
        # 阵列参数
        self.Nt = config.get('Nt', 64)  # 发射阵元数
        self.Nr = config.get('Nr', 6)   # 接收阵元数 64*6通道量级
        self.d_t = config.get('d_t', self.lambda0/2)  # 发射阵元间距
        self.d_r = config.get('d_r', self.lambda0/2)  # 接收阵元间距
        
        # 频控阵参数
        self.delta_f = config.get('delta_f', 1e3)  # 频偏 1kHz
        self.freq_weights = config.get('freq_weights', np.ones(self.Nt))  # 频率权重
        
        # 线性调频脉冲参数
        self.Tp = config.get('Tp', 10e-6)  # 脉冲宽度 10us
        self.B = config.get('B', 10e6)     # 带宽 10MHz
        self.k = self.B / self.Tp          # 调频斜率
        self.PRI_list = config.get('PRI_list', [1e-3, 1.1e-3, 1.2e-3, 1.3e-3])  # 4个不同PRI
        self.Np = len(self.PRI_list)  # 脉冲数
        
        # 平台参数
        self.v_platform = config.get('v_platform', 150)  # 平台速度 150m/s
        self.h_platform = config.get('h_platform', 5000)  # 平台高度 5000m
        
        # 杂波参数
        self.clutter_model = config.get('clutter_model', 'morchin')  # 'morchin' 或 'sea'
        self.theta_range = config.get('theta_range', (-90, 90))  # 方位角范围
        self.phi_range = config.get('phi_range', (0, 90))     # 俯仰角范围
        self.n_clutter_patches = config.get('n_clutter_patches', 181)  # 杂波片数
        
        # 处理参数
        self.range_bins = config.get('range_bins', 1000)  # 距离单元数
        self.doppler_bins = config.get('doppler_bins', 256)  # 多普勒单元数
        self.max_range = config.get('max_range', 50000)  # 最大距离 50km
        
        # STAP参数
        self.Ns = config.get('Ns', 3)  # 空时处理快拍数
        
        # 采样参数
        self.fs = config.get('fs', 20e6)  # 采样率 20MHz
        self.samps_per_pri = int(self.PRI_list[0] * self.fs)  # 每个PRI的采样点数
        
        # GPU内存管理
        self.gpu_memory_fraction = config.get('gpu_memory_fraction', 0.8)  # GPU内存使用比例
        
        self._initialize_arrays()
        
    def _initialize_arrays(self):
        """初始化数组"""
        # 频率偏移数组
        self.freq_offsets = np.arange(self.Nt) * self.delta_f
        
        # 阵元位置
        self.tx_positions = np.arange(self.Nt) * self.d_t
        self.rx_positions = np.arange(self.Nr) * self.d_r
        
        # 杂波角度网格
        self.theta_clutter = np.linspace(self.theta_range[0], self.theta_range[1], self.n_clutter_patches)
        self.phi_clutter = np.linspace(self.phi_range[0], self.phi_range[1], self.n_clutter_patches//2)
        
        # 初始化GPU内存（如果可用）
        if self.use_gpu and GPU_AVAILABLE:
            self._initialize_gpu_arrays()
    
    def _initialize_gpu_arrays(self):
        """初始化GPU数组"""
        try:
            # 将常用数组转移到GPU
            self.freq_offsets_gpu = cp.asarray(self.freq_offsets)
            self.tx_positions_gpu = cp.asarray(self.tx_positions)
            self.rx_positions_gpu = cp.asarray(self.rx_positions)
            self.freq_weights_gpu = cp.asarray(self.freq_weights)
            print(f"[GPU] GPU数组初始化成功，使用 {self.Nt}×{self.Nr} 通道")
        except Exception as e:
            print(f"[GPU] GPU初始化失败，回退到CPU: {e}")
            self.use_gpu = False
    
    def _to_gpu(self, array):
        """将数组转移到GPU"""
        if self.use_gpu and GPU_AVAILABLE:
            return cp.asarray(array)
        return array
    
    def _to_cpu(self, array):
        """将数组从GPU转移回CPU"""
        if self.use_gpu and GPU_AVAILABLE and hasattr(array, 'get'):
            return cp.asnumpy(array)
        return array
    
    def generate_lfm_pulse(self, pri_idx: int, device='auto') -> np.ndarray:
        """
        生成线性调频脉冲信号
        
        Args:
            pri_idx: PRI索引
            device: 计算设备 ('auto', 'cpu', 'gpu')
            
        Returns:
            线性调频脉冲信号 [time_samples]
        """
        PRI = self.PRI_list[pri_idx]
        t = np.arange(0, PRI, 1/self.fs)
        
        # 线性调频脉冲
        pulse = np.zeros(len(t), dtype=complex)
        pulse_idx = t <= self.Tp
        pulse[pulse_idx] = np.exp(1j * pi * self.k * t[pulse_idx]**2)
        
        # 选择计算设备
        if device == 'auto':
            device = 'gpu' if self.use_gpu else 'cpu'
        
        if device == 'gpu' and GPU_AVAILABLE:
            return self._to_gpu(pulse)
        
        return pulse
    
    def generate_transmit_signals(self, pri_idx: int) -> np.ndarray:
        """
        生成每个发射通道的信号（考虑频偏和相位权重）
        
        Args:
            pri_idx: PRI索引
            
        Returns:
            发射信号矩阵 [Nt, time_samples]
        """
        PRI = self.PRI_list[pri_idx]
        t = np.arange(0, PRI, 1/self.fs)
        
        # 基带脉冲
        base_pulse = np.exp(1j * pi * self.k * (t[t <= self.Tp])**2)
        full_pulse = np.zeros(len(t), dtype=complex)
        full_pulse[t <= self.Tp] = base_pulse
        
        if self.use_gpu and GPU_AVAILABLE:
            t_gpu = self._to_gpu(t)
            full_pulse_gpu = self._to_gpu(full_pulse)
            tx_signals = cp.zeros((self.Nt, len(t)), dtype=complex)
            
            # GPU并行计算发射信号
            for i in range(self.Nt):
                freq_offset = self.freq_offsets[i]
                phase_mod = cp.exp(1j * 2 * pi * freq_offset * t_gpu)
                tx_signals[i] = full_pulse_gpu * phase_mod * self.freq_weights_gpu[i]
            
            return self._to_cpu(tx_signals)
        else:
            # CPU计算
            tx_signals = np.zeros((self.Nt, len(t)), dtype=complex)
            for i in range(self.Nt):
                freq_offset = self.freq_offsets[i]
                phase_mod = np.exp(1j * 2 * pi * freq_offset * t)
                tx_signals[i] = full_pulse * phase_mod * self.freq_weights[i]
            
            return tx_signals
    
    def morchin_clutter_model(self, theta: float, phi: float, range_val: float) -> float:
        """Morchin杂波模型"""
        theta_graze = phi  # 擦地角
        
        # 后向散射系数
        if theta_graze > 0:
            sigma0 = 0.1 * np.sin(theta_graze)**2 / (theta_graze + 0.01)**2
        else:
            sigma0 = 0.001
            
        range_factor = (self.lambda0 / (4 * pi * range_val))**4
        return sigma0 * range_factor
    
    def sea_clutter_model(self, theta: float, phi: float, range_val: float, wind_speed: float = 10) -> float:
        """海杂波模型"""
        theta_graze = phi
        
        # GIT海杂波模型简化版
        if theta_graze > 0:
            sigma0 = 1e-3 * (wind_speed**2) * np.exp(-theta_graze / 0.1)
        else:
            sigma0 = 1e-6
            
        range_factor = (self.lambda0 / (4 * pi * range_val))**4
        return sigma0 * range_factor
    
    def generate_clutter_patches(self) -> list:
        """生成4π空间杂波片"""
        clutter_patches = []
        
        for theta_idx, theta in enumerate(self.theta_clutter):
            for phi_idx, phi in enumerate(self.phi_clutter):
                phi_rad = np.radians(phi)
                if np.abs(np.cos(phi_rad)) < 0.01:
                    continue
                    
                slant_range = self.h_platform / np.cos(phi_rad)
                if slant_range <= 0 or slant_range > self.max_range:
                    continue
                    
                # 计算杂波反射系数
                if self.clutter_model == 'morchin':
                    sigma = self.morchin_clutter_model(theta, phi, slant_range)
                else:
                    sigma = self.sea_clutter_model(theta, phi, slant_range)
                
                if sigma <= 0:
                    sigma = 1e-10
                
                # 多普勒频率
                fd = 2 * self.v_platform * np.sin(np.radians(theta)) * np.cos(phi_rad) / self.lambda0
                
                # 双程传播延迟
                delay = 2 * slant_range / self.c
                
                patch = {
                    'theta': theta,
                    'phi': phi,
                    'range': slant_range,
                    'sigma': sigma,
                    'fd': fd,
                    'delay': delay,
                    'theta_idx': theta_idx,
                    'phi_idx': phi_idx
                }
                
                clutter_patches.append(patch)
        
        # 确保至少有一些杂波片
        if len(clutter_patches) == 0:
            default_angles = [(0, 30), (-15, 45), (15, 45), (0, 60)]
            for theta, phi in default_angles:
                phi_rad = np.radians(phi)
                slant_range = self.h_platform / np.cos(phi_rad)
                sigma = self.morchin_clutter_model(theta, phi, slant_range)
                fd = 2 * self.v_platform * np.sin(np.radians(theta)) * np.cos(phi_rad) / self.lambda0
                delay = 2 * slant_range / self.c
                
                patch = {
                    'theta': theta, 'phi': phi, 'range': slant_range,
                    'sigma': sigma, 'fd': fd, 'delay': delay,
                    'theta_idx': 0, 'phi_idx': 0
                }
                clutter_patches.append(patch)
                
        return clutter_patches
    
    def compute_propagation_response(self, tx_idx: int, rx_idx: int, patch: dict, pri_idx: int, t: np.ndarray) -> np.ndarray:
        """
        计算单个发射-接收-杂波片组合的传播响应
        
        Args:
            tx_idx: 发射阵元索引
            rx_idx: 接收阵元索引
            patch: 杂波片参数
            pri_idx: PRI索引
            t: 时间轴
            
        Returns:
            复信号响应
        """
        # 几何参数
        theta_rad = np.radians(patch['theta'])
        phi_rad = np.radians(patch['phi'])
        
        # 发射路径相位
        tx_phase = 2 * pi * self.tx_positions[tx_idx] * np.sin(theta_rad) * np.cos(phi_rad) / self.lambda0
        
        # 接收路径相位
        rx_phase = 2 * pi * self.rx_positions[rx_idx] * np.sin(theta_rad) * np.cos(phi_rad) / self.lambda0
        
        # 多普勒相位
        PRI = self.PRI_list[pri_idx]
        doppler_phase = 2 * pi * patch['fd'] * t
        
        # 延迟（采样点数）
        delay_samples = int(patch['delay'] * self.fs)
        
        # 频偏相位（发射阵元）
        freq_phase = 2 * pi * self.freq_offsets[tx_idx] * t
        
        # 综合响应
        amplitude = np.sqrt(patch['sigma']) * self.freq_weights[tx_idx]
        response = amplitude * np.exp(1j * (tx_phase + rx_phase + doppler_phase + freq_phase))
        
        return response, delay_samples
    
    def simulate_clutter_returns_precise(self, clutter_patches: list) -> np.ndarray:
        """
        精确模拟杂波回波（发射×杂波片×接收求和方式）
        
        Args:
            clutter_patches: 杂波片列表
            
        Returns:
            接收数据 [Nr, time_samples, Np]
        """
        print("开始精确杂波回波建模...")
        
        # 初始化接收数据 [Nr, time_samples, Np]
        max_samps = max(int(self.PRI_list[-1] * self.fs), self.samps_per_pri)
        rx_data = np.zeros((self.Nr, max_samps, self.Np), dtype=complex)
        
        if self.use_gpu and GPU_AVAILABLE:
            print("[GPU] 使用GPU加速计算...")
            return self._simulate_clutter_returns_gpu(clutter_patches, rx_data)
        else:
            print("[CPU] 使用CPU计算...")
            return self._simulate_clutter_returns_cpu(clutter_patches, rx_data)
    
    def _simulate_clutter_returns_cpu(self, clutter_patches: list, rx_data: np.ndarray) -> np.ndarray:
        """CPU版本的精确杂波回波计算"""
        for pri_idx in range(self.Np):
            PRI = self.PRI_list[pri_idx]
            t = np.arange(0, PRI, 1/self.fs)
            
            print(f"  处理PRI {pri_idx+1}/{self.Np}...")
            
            for tx_idx in range(self.Nt):
                # 生成发射信号
                tx_signal = self.generate_transmit_signals(pri_idx)[tx_idx]
                
                for patch in clutter_patches:
                    for rx_idx in range(self.Nr):
                        # 计算传播响应
                        response, delay_samples = self.compute_propagation_response(
                            tx_idx, rx_idx, patch, pri_idx, t
                        )
                        
                        # 卷积发射信号和信道响应
                        conv_result = signal.convolve(tx_signal, response, mode='full')
                        
                        # 添加延迟并叠加到接收数据
                        end_idx = min(delay_samples + len(conv_result), rx_data.shape[1])
                        conv_len = min(len(conv_result), end_idx - delay_samples)
                        
                        if conv_len > 0 and delay_samples < rx_data.shape[1]:
                            rx_data[rx_idx, delay_samples:delay_samples+conv_len, pri_idx] += conv_result[:conv_len]
        
        return rx_data
    
    def _simulate_clutter_returns_gpu(self, clutter_patches: list, rx_data: np.ndarray) -> np.ndarray:
        """GPU加速版本的精确杂波回波计算"""
        try:
            # 将数据转移到GPU
            rx_data_gpu = cp.zeros_like(rx_data, dtype=complex)
            
            for pri_idx in range(self.Np):
                PRI = self.PRI_list[pri_idx]
                t_gpu = cp.arange(0, PRI, 1/self.fs)
                
                print(f"  [GPU] 处理PRI {pri_idx+1}/{self.Np}...")
                
                # 批量处理发射信号
                tx_signals_gpu = cp.zeros((self.Nt, len(t_gpu)), dtype=complex)
                for tx_idx in range(self.Nt):
                    freq_phase = cp.exp(1j * 2 * pi * self.freq_offsets_gpu[tx_idx] * t_gpu)
                    base_pulse = cp.exp(1j * pi * self.k * t_gpu[t_gpu <= self.Tp]**2)
                    full_pulse = cp.zeros(len(t_gpu), dtype=complex)
                    full_pulse[t_gpu <= self.Tp] = base_pulse
                    tx_signals_gpu[tx_idx] = full_pulse * freq_phase * self.freq_weights_gpu[tx_idx]
                
                # GPU并行处理所有杂波片
                for patch in clutter_patches:
                    # 预计算几何参数
                    theta_rad = cp.radians(patch['theta'])
                    phi_rad = cp.radians(patch['phi'])
                    
                    for tx_idx in range(self.Nt):
                        # 发射相位
                        tx_phase = cp.exp(1j * 2 * pi * self.tx_positions_gpu[tx_idx] * 
                                        cp.sin(theta_rad) * cp.cos(phi_rad) / self.lambda0)
                        
                        # 多普勒相位
                        doppler_phase = cp.exp(1j * 2 * pi * patch['fd'] * t_gpu)
                        
                        # 信道响应
                        amplitude = cp.sqrt(patch['sigma']) * self.freq_weights_gpu[tx_idx]
                        response = amplitude * tx_phase * doppler_phase
                        
                        # 与发射信号卷积（使用FFT加速）
                        tx_signal = tx_signals_gpu[tx_idx]
                        conv_result = cufft.ifft(cufft.fft(tx_signal) * cufft.fft(response))
                        
                        # 添加到所有接收通道
                        delay_samples = int(patch['delay'] * self.fs)
                        for rx_idx in range(self.Nr):
                            rx_phase = cp.exp(1j * 2 * pi * self.rx_positions_gpu[rx_idx] * 
                                            cp.sin(theta_rad) * cp.cos(phi_rad) / self.lambda0)
                            
                            # 添加到接收数据
                            if delay_samples < rx_data_gpu.shape[1]:
                                conv_with_rx = conv_result * rx_phase
                                conv_len = min(len(conv_with_rx), rx_data_gpu.shape[1] - delay_samples)
                                if conv_len > 0:
                                    rx_data_gpu[rx_idx, delay_samples:delay_samples+conv_len, pri_idx] += \
                                        conv_with_rx[:conv_len]
            
            # 转回CPU
            return self._to_cpu(rx_data_gpu)
            
        except Exception as e:
            print(f"[GPU] GPU计算失败，回退到CPU: {e}")
            return self._simulate_clutter_returns_cpu(clutter_patches, rx_data)
    
    def digital_downconversion(self, rx_data: np.ndarray) -> np.ndarray:
        """
        数字下变频到基带（基于第一个通道的载频f0）
        
        Args:
            rx_data: 接收数据 [Nr, time_samples, Np]
            
        Returns:
            基带信号 [Nr, time_samples, Np]
        """
        print("执行数字下变频...")
        
        if self.use_gpu and GPU_AVAILABLE:
            return self._digital_downconversion_gpu(rx_data)
        else:
            return self._digital_downconversion_cpu(rx_data)
    
    def _digital_downconversion_cpu(self, rx_data: np.ndarray) -> np.ndarray:
        """CPU版本下变频"""
        baseband_data = np.zeros_like(rx_data, dtype=complex)
        
        # 处理实际的数据维度
        actual_nr = rx_data.shape[0]
        actual_np = rx_data.shape[2] if rx_data.ndim > 2 else 1
        
        for pri_idx in range(min(actual_np, self.Np)):
            PRI = self.PRI_list[pri_idx] if pri_idx < len(self.PRI_list) else self.PRI_list[0]
            t = np.arange(0, PRI, 1/self.fs)
            
            # 本振信号（基于第一个阵元的载频f0）
            lo_signal = np.exp(-1j * 2 * pi * self.fc * t)
            
            # 下变频
            for rx_idx in range(min(actual_nr, self.Nr)):
                if rx_idx < rx_data.shape[0] and pri_idx < rx_data.shape[2]:
                    slice_len = min(len(t), rx_data.shape[1])
                    baseband_data[rx_idx, :slice_len, pri_idx] = \
                        rx_data[rx_idx, :slice_len, pri_idx] * lo_signal[:slice_len]
        
        return baseband_data
    
    def _digital_downconversion_gpu(self, rx_data: np.ndarray) -> np.ndarray:
        """GPU版本下变频"""
        try:
            rx_data_gpu = self._to_gpu(rx_data)
            baseband_gpu = cp.zeros_like(rx_data_gpu, dtype=complex)
            
            for pri_idx in range(self.Np):
                PRI = self.PRI_list[pri_idx]
                t_gpu = cp.arange(0, PRI, 1/self.fs)
                
                # 本振信号
                lo_signal = cp.exp(-1j * 2 * pi * self.fc * t_gpu)
                
                # GPU并行下变频
                for rx_idx in range(self.Nr):
                    baseband_gpu[rx_idx, :len(t_gpu), pri_idx] = \
                        rx_data_gpu[rx_idx, :len(t_gpu), pri_idx] * lo_signal
            
            return self._to_cpu(baseband_gpu)
            
        except Exception as e:
            print(f"[GPU] GPU下变频失败，回退到CPU: {e}")
            return self._digital_downconversion_cpu(rx_data)
    
    def digital_beamforming(self, baseband_data: np.ndarray, beam_angles: np.ndarray) -> np.ndarray:
        """
        数字波束形成
        
        Args:
            baseband_data: 基带数据 [Nr, time_samples, Np]
            beam_angles: 波束方向列表
            
        Returns:
            波束形成后数据 [Nbeams, time_samples, Np]
        """
        print("执行数字波束形成...")
        
        n_beams = len(beam_angles)
        n_samples = baseband_data.shape[1]
        n_pulses = baseband_data.shape[2]
        
        beam_data = np.zeros((n_beams, n_samples, n_pulses), dtype=complex)
        
        for beam_idx, beam_angle in enumerate(beam_angles):
            # 计算波束形成权重
            w_beam = np.exp(-1j * 2 * pi * self.d_r * np.sin(np.radians(beam_angle)) * 
                           np.arange(self.Nr) / self.lambda0) / np.sqrt(self.Nr)
            
            # 波束形成
            for pulse_idx in range(n_pulses):
                beam_data[beam_idx, :, pulse_idx] = np.conj(w_beam).T @ baseband_data[:, :, pulse_idx]
        
        return beam_data
    
    def stap_processing(self, beam_data: np.ndarray) -> np.ndarray:
        """STAP处理"""
        print("执行STAP处理...")
        
        n_beams, n_samples, n_pulses = beam_data.shape
        
        # 距离-多普勒处理
        range_doppler_data = np.zeros((n_beams, n_samples // 10, self.doppler_bins), dtype=complex)
        
        for beam_idx in range(n_beams):
            # 分距离单元处理
            for range_idx in range(0, n_samples // 10):
                # 提取快拍数据
                x_data = beam_data[beam_idx, range_idx*10:(range_idx+1)*10, :]
                
                # 计算协方差矩阵
                x_vector = x_data.reshape(-1, 1)
                Rxx = x_vector @ x_vector.conj().T
                
                # 对角加载
                Rxx += 0.1 * np.eye(Rxx.shape[0]) * np.mean(np.abs(Rxx))
                
                # STAP权重
                s = np.ones((Rxx.shape[0], 1))
                try:
                    w = np.linalg.inv(Rxx) @ s
                except:
                    w = np.linalg.pinv(Rxx) @ s
                
                # 多普勒处理
                doppler_spectrum = np.zeros(self.doppler_bins, dtype=complex)
                for doppler_idx in range(self.doppler_bins):
                    freq = doppler_idx * 1000 / self.doppler_bins  # Hz
                    doppler_vector = np.exp(1j * 2 * pi * freq * np.arange(n_pulses) * self.PRI_list[0])
                    doppler_spectrum[doppler_idx] = np.conj(w.T) @ x_vector * np.mean(doppler_vector)
                
                range_doppler_data[beam_idx, range_idx, :] = doppler_spectrum
        
        return range_doppler_data
    
    def run_simulation_precise(self, beam_angles: Optional[np.ndarray] = None) -> Dict:
        """
        运行精确的FDA杂波仿真
        
        Args:
            beam_angles: 波束方向，如果为None则自动生成
            
        Returns:
            仿真结果字典
        """
        print("开始精确机载频控阵杂波仿真...")
        print(f"使用设备: {'GPU' if self.use_gpu else 'CPU'}")
        start_time = time.time()
        
        # 1. 生成杂波片
        print("生成杂波片...")
        clutter_patches = self.generate_clutter_patches()
        print(f"生成 {len(clutter_patches)} 个杂波片")
        
        # 2. 精确模拟杂波回波（发射×杂波片×接收）
        rx_data = self.simulate_clutter_returns_precise(clutter_patches)
        
        # 3. 数字下变频
        baseband_data = self.digital_downconversion(rx_data)
        
        # 4. 数字波束形成
        if beam_angles is None:
            beam_angles = np.linspace(-30, 30, 7)
        beam_data = self.digital_beamforming(baseband_data, beam_angles)
        
        # 5. STAP处理
        stap_data = self.stap_processing(beam_data)
        
        end_time = time.time()
        print(f"仿真完成，耗时: {end_time - start_time:.2f}秒")
        
        return {
            'clutter_patches': clutter_patches,
            'rx_data': rx_data,
            'baseband_data': baseband_data,
            'beam_data': beam_data,
            'stap_data': stap_data,
            'beam_angles': beam_angles,
            'simulation_time': end_time - start_time,
            'device_used': 'GPU' if self.use_gpu else 'CPU'
        }
    
    def compare_performance(self, config: Dict = None) -> Dict:
        """
        比较GPU和CPU性能
        
        Args:
            config: 测试配置
            
        Returns:
            性能比较结果
        """
        if config is None:
            config = {
                'Nt': 32, 'Nr': 4, 'n_clutter_patches': 21,
                'range_bins': 100, 'doppler_bins': 32, 'max_range': 8000
            }
        
        print("GPU vs CPU 性能比较")
        print("=" * 50)
        
        results = {}
        
        # CPU测试
        print("\n1. CPU性能测试...")
        cpu_config = config.copy()
        cpu_config['use_gpu'] = False
        simulator_cpu = AirborneFDASimulatorGPU(cpu_config)
        
        start_time = time.time()
        cpu_results = simulator_cpu.run_simulation_precise()
        cpu_time = time.time() - start_time
        
        print(f"CPU耗时: {cpu_time:.2f}秒")
        
        # GPU测试
        if GPU_AVAILABLE:
            print("\n2. GPU性能测试...")
            gpu_config = config.copy()
            gpu_config['use_gpu'] = True
            simulator_gpu = AirborneFDASimulatorGPU(gpu_config)
            
            start_time = time.time()
            gpu_results = simulator_gpu.run_simulation_precise()
            gpu_time = time.time() - start_time
            
            print(f"GPU耗时: {gpu_time:.2f}秒")
            print(f"加速比: {cpu_time/gpu_time:.2f}x")
            
            results = {
                'cpu_time': cpu_time,
                'gpu_time': gpu_time,
                'speedup': cpu_time / gpu_time,
                'cpu_results': cpu_results,
                'gpu_results': gpu_results
            }
        else:
            print("GPU不可用，跳过GPU测试")
            results = {
                'cpu_time': cpu_time,
                'gpu_time': None,
                'speedup': None,
                'cpu_results': cpu_results,
                'gpu_results': None
            }
        
        return results


def main():
    """主函数"""
    print("机载频控阵杂波仿真系统 - GPU加速版本")
    print("支持精确的发射-杂波片-接收建模和GPU加速")
    print("=" * 60)
    
    # 配置参数
    config = {
        'fc': 10e9,                    # 载频 10GHz
        'Nt': 32,                      # 发射阵元数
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
        'use_gpu': True,               # 使用GPU加速
    }
    
    # 创建仿真器
    simulator = AirborneFDASimulatorGPU(config)
    
    # 运行仿真
    beam_angles = np.linspace(-30, 30, 5)  # 5个波束方向
    results = simulator.run_simulation_precise(beam_angles)
    
    # 性能比较
    perf_results = simulator.compare_performance()
    
    # 显示结果
    print("\n" + "=" * 60)
    print("仿真完成！")
    print(f"设备: {results['device_used']}")
    print(f"仿真时间: {results['simulation_time']:.2f}秒")
    print(f"杂波片数: {len(results['clutter_patches'])}")
    print(f"数据形状: {results['stap_data'].shape}")
    
    if perf_results['speedup']:
        print(f"GPU加速比: {perf_results['speedup']:.2f}x")
    
    print("=" * 60)
    
    return simulator, results


if __name__ == "__main__":
    simulator, results = main()