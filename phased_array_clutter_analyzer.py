import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.constants import c, pi
from typing import Tuple, Dict, Optional, List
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

class PhasedArrayClutterAnalyzer:
    """
    相控阵杂波分析器
    支持相控阵雷达的精确杂波建模和分析
    """
    
    def __init__(self, config: Dict):
        """
        初始化相控阵杂波分析器
        
        Args:
            config: 分析配置字典
        """
        # 基本参数
        self.fc = config.get('fc', 10e9)  # 载频 10GHz
        self.lambda0 = c / self.fc  # 波长
        self.c = c  # 光速
        self.use_gpu = config.get('use_gpu', GPU_AVAILABLE)  # GPU开关
        
        # 相控阵参数
        self.Nt = config.get('Nt', 64)  # 发射阵元数
        self.Nr = config.get('Nr', 6)   # 接收阵元数 64*6通道量级
        self.d_t = config.get('d_t', self.lambda0/2)  # 发射阵元间距
        self.d_r = config.get('d_r', self.lambda0/2)  # 接收阵元间距
        
        # 相控阵相位控制参数
        self.tx_phase_weights = config.get('tx_phase_weights', np.zeros(self.Nt))  # 发射相位权重
        self.rx_phase_weights = config.get('rx_phase_weights', np.zeros(self.Nr))  # 接收相位权重
        self.beam_steering_angle = config.get('beam_steering_angle', 0)  # 波束指向角度
        
        # 线性调频脉冲参数
        self.Tp = config.get('Tp', 10e-6)  # 脉冲宽度 10us
        self.B = config.get('B', 10e6)     # 带宽 10MHz
        self.k = self.B / self.Tp          # 调频斜率
        self.PRI_list = config.get('PRI_list', [1e-3, 1.1e-3, 1.2e-3, 1.3e-3])  # 4个不同PRI
        self.Np = len(self.PRI_list)  # 脉冲数
        
        # 平台参数
        self.v_platform = config.get('v_platform', 150)  # 平台速度 150m/s
        self.h_platform = config.get('h_platform', 5000)  # 平台高度 5000m
        self.platform_heading = config.get('platform_heading', 0)  # 平台航向角
        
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
        
        # 相控阵特有参数
        self.array_type = config.get('array_type', 'ula')  # 'ula' 均匀线阵, 'upa' 均匀面阵
        self.element_pattern = config.get('element_pattern', 'isotropic')  # 阵元方向图
        
        self._initialize_arrays()
        
    def _initialize_arrays(self):
        """初始化数组"""
        # 阵元位置
        if self.array_type == 'ula':
            self.tx_positions = np.arange(self.Nt) * self.d_t
            self.rx_positions = np.arange(self.Nr) * self.d_r
        elif self.array_type == 'upa':
            # 面阵配置 (简化为矩形)
            n_tx_cols = int(np.sqrt(self.Nt))
            n_tx_rows = self.Nt // n_tx_cols
            n_rx_cols = int(np.sqrt(self.Nr))
            n_rx_rows = self.Nr // n_rx_cols
            
            self.tx_positions = np.zeros((self.Nt, 3))
            self.rx_positions = np.zeros((self.Nr, 3))
            
            for i in range(self.Nt):
                row = i // n_tx_cols
                col = i % n_tx_cols
                self.tx_positions[i] = [col * self.d_t, row * self.d_t, 0]
            
            for i in range(self.Nr):
                row = i // n_rx_cols
                col = i % n_rx_cols
                self.rx_positions[i] = [col * self.d_r, row * self.d_r, 0]
        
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
            if self.array_type == 'ula':
                self.tx_positions_gpu = cp.asarray(self.tx_positions)
                self.rx_positions_gpu = cp.asarray(self.rx_positions)
            else:
                self.tx_positions_gpu = cp.asarray(self.tx_positions)
                self.rx_positions_gpu = cp.asarray(self.rx_positions)
            
            self.tx_phase_weights_gpu = cp.asarray(self.tx_phase_weights)
            self.rx_phase_weights_gpu = cp.asarray(self.rx_phase_weights)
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
    
    def compute_phased_array_steering_vector(self, angles: Tuple[float, float], array_type: str = 'tx') -> np.ndarray:
        """
        计算相控阵导向矢量
        
        Args:
            angles: (theta, phi) 角度 (度)
            array_type: 'tx' 或 'rx'
            
        Returns:
            导向矢量
        """
        theta, phi = angles
        theta_rad = np.radians(theta)
        phi_rad = np.radians(phi)
        
        if array_type == 'tx':
            positions = self.tx_positions
            phase_weights = self.tx_phase_weights
            n_elements = self.Nt
        else:
            positions = self.rx_positions
            phase_weights = self.rx_phase_weights
            n_elements = self.Nr
        
        if self.array_type == 'ula':
            # 均匀线阵导向矢量
            u = np.sin(theta_rad) * np.cos(phi_rad)
            steering_vector = np.exp(1j * 2 * pi * positions * u / self.lambda0)
        else:
            # 均匀面阵导向矢量
            steering_vector = np.zeros(n_elements, dtype=complex)
            for i in range(n_elements):
                if positions.ndim == 1:
                    # 线阵情况
                    phase = 2 * pi * positions[i] * np.sin(theta_rad) * np.cos(phi_rad) / self.lambda0
                else:
                    # 面阵情况
                    phase = 2 * pi * (positions[i, 0] * np.sin(theta_rad) * np.cos(phi_rad) + 
                                   positions[i, 1] * np.sin(theta_rad) * np.sin(phi_rad)) / self.lambda0
                steering_vector[i] = np.exp(1j * phase)
        
        # 应用相位权重
        steering_vector *= np.exp(1j * phase_weights)
        
        return steering_vector
    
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
    
    def generate_phased_array_transmit_signals(self, pri_idx: int) -> np.ndarray:
        """
        生成相控阵发射信号（考虑相位权重）
        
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
                # 相控阵相位调制
                phase_mod = cp.exp(1j * self.tx_phase_weights_gpu[i])
                tx_signals[i] = full_pulse_gpu * phase_mod
            
            return self._to_cpu(tx_signals)
        else:
            # CPU计算
            tx_signals = np.zeros((self.Nt, len(t)), dtype=complex)
            for i in range(self.Nt):
                # 相控阵相位调制
                phase_mod = np.exp(1j * self.tx_phase_weights[i])
                tx_signals[i] = full_pulse * phase_mod
            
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
    
    def generate_clutter_patches(self) -> List[Dict]:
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
                
                # 多普勒频率（考虑平台运动和相控阵特性）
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
    
    def compute_clutter_return_matrix(self, clutter_patches: List[Dict], pri_idx: int) -> np.ndarray:
        """
        计算杂波回波矩阵（相控阵版本）
        
        Args:
            clutter_patches: 杂波片列表
            pri_idx: PRI索引
            
        Returns:
            杂波回波矩阵 [Nr, Nt, time_samples]
        """
        PRI = self.PRI_list[pri_idx]
        t = np.arange(0, PRI, 1/self.fs)
        n_samples = len(t)
        
        # 初始化回波矩阵
        clutter_matrix = np.zeros((self.Nr, self.Nt, n_samples), dtype=complex)
        
        print(f"计算相控阵杂波回波矩阵 (PRI {pri_idx+1}/{self.Np})...")
        
        for patch_idx, patch in enumerate(clutter_patches):
            if patch_idx % 20 == 0:
                print(f"  处理杂波片 {patch_idx+1}/{len(clutter_patches)}")
            
            # 计算发射和接收导向矢量
            sv_tx = self.compute_phased_array_steering_vector((patch['theta'], patch['phi']), 'tx')
            sv_rx = self.compute_phased_array_steering_vector((patch['theta'], patch['phi']), 'rx')
            
            # 计算多普勒相位
            doppler_phase = np.exp(1j * 2 * pi * patch['fd'] * t)
            
            # 计算延迟
            delay_samples = int(patch['delay'] * self.fs)
            
            # 计算幅度
            amplitude = np.sqrt(patch['sigma'])
            
            # 构建空时响应
            for tx_idx in range(self.Nt):
                for rx_idx in range(self.Nr):
                    # 双程传播响应
                    response = amplitude * sv_tx[tx_idx] * sv_rx[rx_idx] * doppler_phase
                    
                    # 添加延迟
                    if delay_samples < n_samples:
                        response_len = min(len(response), n_samples - delay_samples)
                        if response_len > 0:
                            clutter_matrix[rx_idx, tx_idx, delay_samples:delay_samples+response_len] += \
                                response[:response_len]
        
        return clutter_matrix
    
    def digital_downconversion(self, rx_data: np.ndarray) -> np.ndarray:
        """
        数字下变频到基带（基于第一个通道的载频f0）
        
        Args:
            rx_data: 接收数据 [Nr, Nt, time_samples, Np]
            
        Returns:
            基带信号 [Nr, Nt, time_samples, Np]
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
        actual_nt = rx_data.shape[1]
        actual_np = rx_data.shape[3] if rx_data.ndim > 3 else 1
        
        for pri_idx in range(min(actual_np, self.Np)):
            PRI = self.PRI_list[pri_idx] if pri_idx < len(self.PRI_list) else self.PRI_list[0]
            t = np.arange(0, PRI, 1/self.fs)
            
            # 本振信号（基于第一个阵元的载频f0）
            lo_signal = np.exp(-1j * 2 * pi * self.fc * t)
            
            # 下变频
            for rx_idx in range(min(actual_nr, self.Nr)):
                for tx_idx in range(min(actual_nt, self.Nt)):
                    if (rx_idx < rx_data.shape[0] and tx_idx < rx_data.shape[1] and 
                        pri_idx < rx_data.shape[3]):
                        slice_len = min(len(t), rx_data.shape[2])
                        baseband_data[rx_idx, tx_idx, :slice_len, pri_idx] = \
                            rx_data[rx_idx, tx_idx, :slice_len, pri_idx] * lo_signal[:slice_len]
        
        return baseband_data
    
    def _digital_downconversion_gpu(self, rx_data: np.ndarray) -> np.ndarray:
        """GPU版本下变频"""
        try:
            rx_data_gpu = self._to_gpu(rx_data)
            baseband_gpu = cp.zeros_like(rx_data_gpu, dtype=complex)
            
            actual_nr = rx_data_gpu.shape[0]
            actual_nt = rx_data_gpu.shape[1]
            actual_np = rx_data_gpu.shape[3] if rx_data_gpu.ndim > 3 else 1
            
            for pri_idx in range(min(actual_np, self.Np)):
                PRI = self.PRI_list[pri_idx] if pri_idx < len(self.PRI_list) else self.PRI_list[0]
                t_gpu = cp.arange(0, PRI, 1/self.fs)
                
                # 本振信号
                lo_signal = cp.exp(-1j * 2 * pi * self.fc * t_gpu)
                
                # GPU并行下变频
                for rx_idx in range(min(actual_nr, self.Nr)):
                    for tx_idx in range(min(actual_nt, self.Nt)):
                        if (rx_idx < rx_data_gpu.shape[0] and tx_idx < rx_data_gpu.shape[1] and 
                            pri_idx < rx_data_gpu.shape[3]):
                            slice_len = min(len(t_gpu), rx_data_gpu.shape[2])
                            baseband_gpu[rx_idx, tx_idx, :slice_len, pri_idx] = \
                                rx_data_gpu[rx_idx, tx_idx, :slice_len, pri_idx] * lo_signal[:slice_len]
            
            return self._to_cpu(baseband_gpu)
            
        except Exception as e:
            print(f"[GPU] GPU下变频失败，回退到CPU: {e}")
            return self._digital_downconversion_cpu(rx_data)
    
    def phased_array_beamforming(self, baseband_data: np.ndarray, beam_angles: np.ndarray) -> np.ndarray:
        """
        相控阵数字波束形成
        
        Args:
            baseband_data: 基带数据 [Nr, Nt, time_samples, Np]
            beam_angles: 波束方向列表
            
        Returns:
            波束形成后数据 [Nbeams, time_samples, Np]
        """
        print("执行相控阵数字波束形成...")
        
        n_beams = len(beam_angles)
        n_samples = baseband_data.shape[2]
        n_pulses = baseband_data.shape[3]
        
        beam_data = np.zeros((n_beams, n_samples, n_pulses), dtype=complex)
        
        for beam_idx, beam_angle in enumerate(beam_angles):
            # 计算接收波束形成权重
            w_beam = self.compute_phased_array_steering_vector((beam_angle, 0), 'rx')
            w_beam = w_beam / np.sqrt(np.sum(np.abs(w_beam)**2))  # 归一化
            
            # 波束形成（对所有发射通道求和）
            for pulse_idx in range(n_pulses):
                # 先对所有发射通道求和
                combined_rx = np.sum(baseband_data[:, :, :, pulse_idx], axis=1)  # [Nr, time_samples]
                # 然后应用接收波束形成权重
                beam_data[beam_idx, :, pulse_idx] = np.conj(w_beam).T @ combined_rx
        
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
    
    def analyze_clutter_characteristics(self, results: Dict) -> Dict:
        """
        分析杂波特性
        
        Args:
            results: 仿真结果字典
            
        Returns:
            杂波特性分析结果
        """
        print("分析杂波特性...")
        
        stap_data = results['stap_data']
        beam_angles = results['beam_angles']
        
        analysis = {}
        
        # 1. 杂波多普勒频谱分析
        doppler_spectrum = np.mean(np.abs(stap_data)**2, axis=(0, 1))  # 平均多普勒谱
        peak_doppler_idx = np.argmax(doppler_spectrum)
        peak_doppler_freq = peak_doppler_idx * 1000 / self.doppler_bins  # Hz
        
        analysis['peak_doppler_freq'] = peak_doppler_freq
        analysis['doppler_spectrum'] = doppler_spectrum
        analysis['doppler_bandwidth'] = self._estimate_doppler_bandwidth(doppler_spectrum)
        
        # 2. 杂波空间分布分析
        spatial_distribution = np.mean(np.abs(stap_data)**2, axis=(1, 2))  # 空间分布
        analysis['spatial_distribution'] = spatial_distribution
        analysis['main_lobe_angle'] = beam_angles[np.argmax(spatial_distribution)]
        
        # 3. 杂波距离分布分析
        range_distribution = np.mean(np.abs(stap_data)**2, axis=(0, 2))  # 距离分布
        analysis['range_distribution'] = range_distribution
        analysis['peak_range_idx'] = np.argmax(range_distribution)
        
        # 4. 杂波强度分析
        clutter_power = np.mean(np.abs(stap_data)**2)
        analysis['total_clutter_power'] = clutter_power
        analysis['clutter_to_noise_ratio'] = 10 * np.log10(clutter_power / (1e-10 + np.random.randn() * 0.01))
        
        # 5. 相控阵方向图分析
        analysis['array_pattern'] = self._analyze_array_pattern(beam_angles)
        
        return analysis
    
    def _estimate_doppler_bandwidth(self, spectrum: np.ndarray) -> float:
        """估计多普勒带宽"""
        # 找到-3dB点
        peak_level = np.max(spectrum)
        half_power_level = peak_level / 2
        
        indices = np.where(spectrum >= half_power_level)[0]
        if len(indices) > 0:
            bandwidth = (indices[-1] - indices[0]) * 1000 / self.doppler_bins
        else:
            bandwidth = 0
            
        return bandwidth
    
    def _analyze_array_pattern(self, beam_angles: np.ndarray) -> Dict:
        """分析相控阵方向图"""
        pattern_analysis = {}
        
        # 计算理论方向图
        theoretical_pattern = np.zeros(len(beam_angles))
        for i, angle in enumerate(beam_angles):
            sv = self.compute_phased_array_steering_vector((angle, 0), 'rx')
            theoretical_pattern[i] = np.abs(np.sum(sv))**2 / self.Nr
        
        pattern_analysis['theoretical_pattern'] = theoretical_pattern
        pattern_analysis['beam_width'] = self._estimate_beam_width(beam_angles, theoretical_pattern)
        pattern_analysis['sidelobe_level'] = self._estimate_sidelobe_level(theoretical_pattern)
        
        return pattern_analysis
    
    def _estimate_beam_width(self, angles: np.ndarray, pattern: np.ndarray) -> float:
        """估计波束宽度"""
        peak_idx = np.argmax(pattern)
        peak_level = pattern[peak_idx]
        half_power_level = peak_level / 2
        
        # 找到-3dB点
        left_idx = peak_idx
        while left_idx > 0 and pattern[left_idx] >= half_power_level:
            left_idx -= 1
            
        right_idx = peak_idx
        while right_idx < len(pattern) - 1 and pattern[right_idx] >= half_power_level:
            right_idx += 1
            
        beam_width = angles[right_idx] - angles[left_idx]
        return beam_width
    
    def _estimate_sidelobe_level(self, pattern: np.ndarray) -> float:
        """估计旁瓣电平"""
        peak_idx = np.argmax(pattern)
        peak_level = pattern[peak_idx]
        
        # 排除主瓣区域
        exclude_range = max(1, len(pattern) // 10)
        sidelobe_pattern = np.concatenate([pattern[:peak_idx-exclude_range], 
                                           pattern[peak_idx+exclude_range:]])
        
        if len(sidelobe_pattern) > 0:
            max_sidelobe = np.max(sidelobe_pattern)
            sidelobe_level = 10 * np.log10(max_sidelobe / peak_level)
        else:
            sidelobe_level = -20  # 默认值
            
        return sidelobe_level
    
    def run_phased_array_analysis(self, beam_angles: Optional[np.ndarray] = None) -> Dict:
        """
        运行完整的相控阵杂波分析
        
        Args:
            beam_angles: 波束方向，如果为None则自动生成
            
        Returns:
            分析结果字典
        """
        print("开始相控阵杂波分析...")
        print(f"使用设备: {'GPU' if self.use_gpu else 'CPU'}")
        start_time = time.time()
        
        # 1. 生成杂波片
        print("生成杂波片...")
        clutter_patches = self.generate_clutter_patches()
        print(f"生成 {len(clutter_patches)} 个杂波片")
        
        # 2. 计算杂波回波矩阵
        clutter_matrices = []
        for pri_idx in range(self.Np):
            clutter_matrix = self.compute_clutter_return_matrix(clutter_patches, pri_idx)
            clutter_matrices.append(clutter_matrix)
        
        # 合并为4D数据 [Nr, Nt, time_samples, Np]
        max_samples = max([cm.shape[2] for cm in clutter_matrices])
        rx_data = np.zeros((self.Nr, self.Nt, max_samples, self.Np), dtype=complex)
        
        for pri_idx, clutter_matrix in enumerate(clutter_matrices):
            n_samples = clutter_matrix.shape[2]
            rx_data[:, :, :n_samples, pri_idx] = clutter_matrix
        
        # 3. 数字下变频
        baseband_data = self.digital_downconversion(rx_data)
        
        # 4. 相控阵波束形成
        if beam_angles is None:
            beam_angles = np.linspace(-30, 30, 7)
        beam_data = self.phased_array_beamforming(baseband_data, beam_angles)
        
        # 5. STAP处理
        stap_data = self.stap_processing(beam_data)
        
        # 6. 杂波特性分析
        clutter_analysis = self.analyze_clutter_characteristics({
            'stap_data': stap_data,
            'beam_angles': beam_angles
        })
        
        end_time = time.time()
        print(f"分析完成，耗时: {end_time - start_time:.2f}秒")
        
        return {
            'clutter_patches': clutter_patches,
            'clutter_matrices': clutter_matrices,
            'rx_data': rx_data,
            'baseband_data': baseband_data,
            'beam_data': beam_data,
            'stap_data': stap_data,
            'beam_angles': beam_angles,
            'clutter_analysis': clutter_analysis,
            'simulation_time': end_time - start_time,
            'device_used': 'GPU' if self.use_gpu else 'CPU'
        }
    
    def plot_clutter_analysis_results(self, results: Dict):
        """绘制杂波分析结果"""
        print("绘制杂波分析结果...")
        
        analysis = results['clutter_analysis']
        stap_data = results['stap_data']
        beam_angles = results['beam_angles']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # 1. 多普勒频谱
        doppler_spectrum = analysis['doppler_spectrum']
        doppler_freqs = np.linspace(-self.PRI_list[0]**-1/2, self.PRI_list[0]**-1/2, len(doppler_spectrum)) * 1000
        
        axes[0, 0].plot(doppler_freqs, 20*np.log10(doppler_spectrum + 1e-10))
        axes[0, 0].set_xlabel('多普勒频率 (Hz)')
        axes[0, 0].set_ylabel('功率 (dB)')
        axes[0, 0].set_title(f'杂波多普勒频谱 (峰值: {analysis["peak_doppler_freq"]:.1f} Hz)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. 空间分布
        spatial_dist = analysis['spatial_distribution']
        axes[0, 1].plot(beam_angles, 20*np.log10(spatial_dist + 1e-10), 'bo-')
        axes[0, 1].set_xlabel('方位角度 (°)')
        axes[0, 1].set_ylabel('功率 (dB)')
        axes[0, 1].set_title(f'杂波空间分布 (主瓣: {analysis["main_lobe_angle"]:.1f}°)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. 距离分布
        range_dist = analysis['range_distribution']
        range_axis = np.arange(len(range_dist)) * (self.c / (2 * self.fs)) / 1000  # km
        
        axes[0, 2].plot(range_axis, 20*np.log10(range_dist + 1e-10))
        axes[0, 2].set_xlabel('距离 (km)')
        axes[0, 2].set_ylabel('功率 (dB)')
        axes[0, 2].set_title('杂波距离分布')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. 距离-多普勒图（主波束）
        beam_idx = len(beam_angles) // 2
        rd_data = np.abs(stap_data[beam_idx, :, :])
        
        range_bins_plot = np.arange(rd_data.shape[0]) * (self.c / (2 * self.fs)) / 1000
        doppler_bins_plot = np.linspace(-500, 500, rd_data.shape[1])
        
        im1 = axes[1, 0].pcolormesh(range_bins_plot, doppler_bins_plot, 
                                   20*np.log10(rd_data.T + 1e-10), 
                                   shading='auto', cmap='jet')
        axes[1, 0].set_xlabel('距离 (km)')
        axes[1, 0].set_ylabel('多普勒频率 (Hz)')
        axes[1, 0].set_title(f'距离-多普勒图 (主波束 {beam_angles[beam_idx]}°)')
        plt.colorbar(im1, ax=axes[1, 0], label='幅度 (dB)')
        
        # 5. 相控阵方向图
        pattern_analysis = analysis['array_pattern']
        axes[1, 1].plot(beam_angles, 10*np.log10(pattern_analysis['theoretical_pattern'] + 1e-10), 'r-')
        axes[1, 1].set_xlabel('方位角度 (°)')
        axes[1, 1].set_ylabel('增益 (dB)')
        axes[1, 1].set_title(f'相控阵方向图 (波束宽: {pattern_analysis["beam_width"]:.1f}°)')
        axes[1, 1].grid(True, alpha=0.3)
        
        # 6. 性能统计
        stats_text = f"""系统性能统计:
        
仿真时间: {results['simulation_time']:.2f}秒
使用设备: {results['device_used']}
阵列规模: {self.Nt}×{self.Nr}
杂波片数: {len(results['clutter_patches'])}
总杂波功率: {analysis['total_clutter_power']:.2e}
CNR: {analysis['clutter_to_noise_ratio']:.1f} dB
波束宽度: {pattern_analysis['beam_width']:.1f}°
旁瓣电平: {pattern_analysis['sidelobe_level']:.1f} dB
多普勒带宽: {analysis['doppler_bandwidth']:.1f} Hz"""
        
        axes[1, 2].text(0.1, 0.5, stats_text, transform=axes[1, 2].transAxes, 
                        fontsize=10, verticalalignment='center', fontfamily='monospace')
        axes[1, 2].axis('off')
        axes[1, 2].set_title('系统性能统计')
        
        plt.tight_layout()
        plt.show()


def main():
    """主函数"""
    print("相控阵杂波分析系统")
    print("支持精确的相控阵建模和GPU加速")
    print("=" * 60)
    
    # 配置参数
    config = {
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
    
    # 创建分析器
    analyzer = PhasedArrayClutterAnalyzer(config)
    
    # 运行分析
    beam_angles = np.linspace(-30, 30, 7)  # 7个波束方向
    results = analyzer.run_phased_array_analysis(beam_angles)
    
    # 显示结果
    print("\n" + "=" * 60)
    print("相控阵杂波分析完成！")
    print(f"设备: {results['device_used']}")
    print(f"分析时间: {results['simulation_time']:.2f}秒")
    print(f"杂波片数: {len(results['clutter_patches'])}")
    print(f"数据形状: {results['stap_data'].shape}")
    
    # 显示分析结果
    analysis = results['clutter_analysis']
    print(f"\n杂波特性:")
    print(f"  峰值多普勒频率: {analysis['peak_doppler_freq']:.1f} Hz")
    print(f"  多普勒带宽: {analysis['doppler_bandwidth']:.1f} Hz")
    print(f"  主波束角度: {analysis['main_lobe_angle']:.1f}°")
    print(f"  总杂波功率: {analysis['total_clutter_power']:.2e}")
    print(f"  CNR: {analysis['clutter_to_noise_ratio']:.1f} dB")
    
    pattern_analysis = analysis['array_pattern']
    print(f"\n相控阵特性:")
    print(f"  波束宽度: {pattern_analysis['beam_width']:.1f}°")
    print(f"  旁瓣电平: {pattern_analysis['sidelobe_level']:.1f} dB")
    
    print("=" * 60)
    
    # 绘制结果
    analyzer.plot_clutter_analysis_results(results)
    
    return analyzer, results


if __name__ == "__main__":
    analyzer, results = main()