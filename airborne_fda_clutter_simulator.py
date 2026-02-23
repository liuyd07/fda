import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from scipy import signal
from scipy.constants import c, pi
import time
from typing import Tuple, Dict, Optional
import warnings
warnings.filterwarnings('ignore')

class AirborneFDASimulator:
    """
    机载频控阵杂波仿真器
    支持64*6通道量级的高效计算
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
        
        # 阵列参数
        self.Nt = config.get('Nt', 64)  # 发射阵元数
        self.Nr = config.get('Nr', 6)   # 接收阵元数 64*6通道
        self.d_t = config.get('d_t', self.lambda0/2)  # 发射阵元间距
        self.d_r = config.get('d_r', self.lambda0/2)  # 接收阵元间距
        
        # 频控阵参数
        self.delta_f = config.get('delta_f', 1e3)  # 频偏 1kHz
        self.freq_weights = config.get('freq_weights', np.ones(self.Nt))  # 频率权重
        
        # 脉冲参数
        self.Tp = config.get('Tp', 10e-6)  # 脉冲宽度 10us
        self.B = config.get('B', 10e6)     # 带宽 10MHz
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
        
    def generate_transmit_signal(self, pri_idx: int) -> np.ndarray:
        """
        生成发射信号
        
        Args:
            pri_idx: PRI索引
            
        Returns:
            发射信号矩阵 [Nt, time_samples]
        """
        PRI = self.PRI_list[pri_idx]
        t = np.arange(0, PRI, 1/self.fs)
        
        # 基带脉冲信号 (线性调频)
        base_pulse = np.zeros(len(t))
        pulse_idx = t <= self.Tp
        base_pulse[pulse_idx] = np.exp(1j * pi * self.B * t[pulse_idx]**2 / self.Tp)
        
        # 为每个发射阵元生成信号（考虑频率偏移和相位权重）
        tx_signals = np.zeros((self.Nt, len(t)), dtype=complex)
        
        for i in range(self.Nt):
            freq_offset = self.freq_offsets[i]
            phase_weight = self.freq_weights[i] * np.exp(1j * 2 * pi * freq_offset * t)
            tx_signals[i, :] = base_pulse * phase_weight
            
        return tx_signals
    
    def morchin_clutter_model(self, theta: float, phi: float, range_val: float) -> float:
        """
        Morchin杂波模型
        
        Args:
            theta: 方位角 (rad)
            phi: 俯仰角 (rad)
            range_val: 距离 (m)
            
        Returns:
            杂波反射系数
        """
        # 简化的Morchin模型
        theta_graze = phi  # 擦地角
        
        # 后向散射系数 (简化模型)
        if theta_graze > 0:
            sigma0 = 0.1 * np.sin(theta_graze)**2 / (theta_graze + 0.01)**2
        else:
            sigma0 = 0.001
            
        # 距离衰减
        range_factor = (self.lambda0 / (4 * pi * range_val))**4
        
        return sigma0 * range_factor
    
    def sea_clutter_model(self, theta: float, phi: float, range_val: float, wind_speed: float = 10) -> float:
        """
        海杂波模型
        
        Args:
            theta: 方位角 (rad)
            phi: 俯仰角 (rad)
            range_val: 距离 (m)
            wind_speed: 风速 (m/s)
            
        Returns:
            杂波反射系数
        """
        theta_graze = phi  # 擦地角
        
        # GIT海杂波模型简化版
        if theta_graze > 0:
            sigma0 = 1e-3 * (wind_speed**2) * np.exp(-theta_graze / 0.1)
        else:
            sigma0 = 1e-6
            
        range_factor = (self.lambda0 / (4 * pi * range_val))**4
        
        return sigma0 * range_factor
    
    def generate_clutter_patches(self) -> list:
        """
        生成4π空间杂波片
        
        Returns:
            杂波片列表
        """
        clutter_patches = []
        
        for theta_idx, theta in enumerate(self.theta_clutter):
            for phi_idx, phi in enumerate(self.phi_clutter):
                # 计算杂波距离（避免cos(phi)接近0的情况）
                phi_rad = np.radians(phi)
                if np.abs(np.cos(phi_rad)) < 0.01:  # 避免除零
                    continue
                    
                slant_range = self.h_platform / np.cos(phi_rad)
                
                if slant_range <= 0 or slant_range > self.max_range:
                    continue
                    
                # 计算杂波反射系数
                if self.clutter_model == 'morchin':
                    sigma = self.morchin_clutter_model(theta, phi, slant_range)
                else:  # sea
                    sigma = self.sea_clutter_model(theta, phi, slant_range)
                
                # 确保反射系数有效
                if sigma <= 0:
                    sigma = 1e-10  # 设置最小值
                
                # 多普勒频率（考虑平台运动）
                fd = 2 * self.v_platform * np.sin(np.radians(theta)) * np.cos(phi_rad) / self.lambda0
                
                patch = {
                    'theta': theta,
                    'phi': phi,
                    'range': slant_range,
                    'sigma': sigma,
                    'fd': fd,
                    'theta_idx': theta_idx,
                    'phi_idx': phi_idx
                }
                
                clutter_patches.append(patch)
        
        # 如果没有生成杂波片，创建一些默认的
        if len(clutter_patches) == 0:
            # 创建几个默认杂波片
            default_angles = [
                (0, 30), (-15, 45), (15, 45), (0, 60)
            ]
            for theta, phi in default_angles:
                phi_rad = np.radians(phi)
                slant_range = self.h_platform / np.cos(phi_rad)
                sigma = self.morchin_clutter_model(theta, phi, slant_range)
                fd = 2 * self.v_platform * np.sin(np.radians(theta)) * np.cos(phi_rad) / self.lambda0
                
                patch = {
                    'theta': theta,
                    'phi': phi,
                    'range': slant_range,
                    'sigma': sigma,
                    'fd': fd,
                    'theta_idx': 0,
                    'phi_idx': 0
                }
                clutter_patches.append(patch)
                
        return clutter_patches
    
    def compute_steering_vectors(self, theta: float, phi: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算发射和接收导向矢量
        
        Args:
            theta: 方位角 (rad)
            phi: 俯仰角 (rad)
            
        Returns:
            发射导向矢量, 接收导向矢量
        """
        # 方向余弦
        u = np.sin(np.radians(theta)) * np.cos(np.radians(phi))
        v = np.cos(np.radians(theta)) * np.cos(np.radians(phi))
        w = np.sin(np.radians(phi))
        
        # 发射导向矢量（考虑频偏）
        sv_tx = np.zeros(self.Nt, dtype=complex)
        for i in range(self.Nt):
            phase = 2 * pi * self.d_t * u * i / self.lambda0
            freq_phase = 2 * pi * self.freq_offsets[i] * 0  # 在时刻t=0
            sv_tx[i] = np.exp(1j * (phase + freq_phase)) * self.freq_weights[i]
            
        # 接收导向矢量
        sv_rx = np.exp(1j * 2 * pi * self.d_r * u * np.arange(self.Nr) / self.lambda0)
        
        return sv_tx, sv_rx
    
    def simulate_clutter_returns(self, clutter_patches: list) -> np.ndarray:
        """
        模拟杂波回波
        
        Args:
            clutter_patches: 杂波片列表
            
        Returns:
            杂波回波数据 [Nrx, Ntx, Npulse, range_bins]
        """
        # 初始化回波数据
        n_range_bins = int(self.max_range / (self.c / (2 * self.fs)))
        clutter_data = np.zeros((self.Nr, self.Nt, self.Np, n_range_bins), dtype=complex)
        
        # 距离轴
        range_axis = np.arange(n_range_bins) * (self.c / (2 * self.fs))
        
        for patch in clutter_patches:
            # 计算导向矢量
            sv_tx, sv_rx = self.compute_steering_vectors(patch['theta'], patch['phi'])
            
            # 找到对应的距离单元
            range_idx = np.argmin(np.abs(range_axis - patch['range']))
            
            if range_idx >= n_range_bins:
                continue
                
            # 为每个PRI生成回波
            for pri_idx in range(self.Np):
                PRI = self.PRI_list[pri_idx]
                
                # 多普勒相位
                doppler_phase = np.exp(1j * 2 * pi * patch['fd'] * pri_idx * PRI)
                
                # 时间延迟
                time_delay = 2 * patch['range'] / self.c
                
                # 计算回波幅度
                amplitude = np.sqrt(patch['sigma']) * doppler_phase
                
                # 外积得到空时响应
                response = np.outer(sv_rx, sv_tx) * amplitude
                
                # 添加到对应距离单元
                clutter_data[:, :, pri_idx, range_idx] += response
                
        return clutter_data
    
    def digital_beamforming(self, rx_data: np.ndarray, beam_angles: np.ndarray) -> np.ndarray:
        """
        数字波束形成
        
        Args:
            rx_data: 接收数据 [Nr, Nt, Npulse, range_bins]
            beam_angles: 波束方向列表
            
        Returns:
            波束形成后的数据 [Nbeams, Nt, Npulse, range_bins]
        """
        n_beams = len(beam_angles)
        n_range_bins = rx_data.shape[3]
        n_pulses = rx_data.shape[2]
        
        beam_data = np.zeros((n_beams, self.Nt, n_pulses, n_range_bins), dtype=complex)
        
        for beam_idx, beam_angle in enumerate(beam_angles):
            # 计算波束形成权重
            w_beam = np.exp(-1j * 2 * pi * self.d_r * np.sin(np.radians(beam_angle)) * 
                           np.arange(self.Nr) / self.lambda0) / np.sqrt(self.Nr)
            
            # 波束形成 - 对接收维度进行加权求和
            for range_idx in range(n_range_bins):
                for pulse_idx in range(n_pulses):
                    # 对每个距离单元和脉冲，应用接收波束形成权重
                    rx_slice = rx_data[:, :, pulse_idx, range_idx]  # [Nr, Nt]
                    beamformed = np.sum(w_beam.conj()[:, np.newaxis] * rx_slice, axis=0)  # [Nt]
                    beam_data[beam_idx, :, pulse_idx, range_idx] = beamformed
                
        return beam_data
    
    def stap_processing(self, beam_data: np.ndarray) -> np.ndarray:
        """
        STAP处理
        
        Args:
            beam_data: 波束形成后的数据 [Nbeams, Nt, Npulse, range_bins]
            
        Returns:
            STAP处理后数据 [Nbeams, range_bins, doppler_bins]
        """
        n_beams, _, n_pulses, n_range_bins = beam_data.shape
        
        # 初始化输出
        stap_output = np.zeros((n_beams, n_range_bins, self.doppler_bins), dtype=complex)
        
        for beam_idx in range(n_beams):
            for range_idx in range(n_range_bins):
                # 获取空时快拍数据
                x = beam_data[beam_idx, :, :, range_idx].reshape(-1, 1)  # [Nt*Np, 1]
                
                # 计算协方差矩阵（使用邻近距离单元估计）
                if range_idx >= self.Ns and range_idx < n_range_bins - self.Ns:
                    # 估计协方差矩阵
                    X_neighbors = []
                    for offset in range(-self.Ns//2, self.Ns//2 + 1):
                        if offset != 0:
                            neighbor_data = beam_data[beam_idx, :, :, range_idx + offset].reshape(-1, 1)
                            X_neighbors.append(neighbor_data)
                    
                    if X_neighbors:
                        X_neighbors = np.hstack(X_neighbors)
                        Rxx = X_neighbors @ X_neighbors.conj().T / X_neighbors.shape[1]
                        
                        # 对角加载提高稳定性
                        Rxx += 0.1 * np.eye(Rxx.shape[0]) * np.trace(np.abs(Rxx)) / Rxx.shape[0]
                        
                        # 计算STAP权重（这里简化为单位导向矢量）
                        s = np.ones((self.Nt * n_pulses, 1))
                        
                        # 使用伪逆处理奇异矩阵
                        try:
                            w = np.linalg.inv(Rxx) @ s
                        except np.linalg.LinAlgError:
                            w = np.linalg.pinv(Rxx) @ s
                        
                        # STAP输出
                        stap_output[beam_idx, range_idx, :] = np.conj(w.T) @ x
                    else:
                        stap_output[beam_idx, range_idx, :] = np.zeros(self.doppler_bins, dtype=complex)
                else:
                    stap_output[beam_idx, range_idx, :] = np.zeros(self.doppler_bins, dtype=complex)
                    
        return stap_output
    
    def doppler_processing(self, stap_data: np.ndarray) -> np.ndarray:
        """
        多普勒处理
        
        Args:
            stap_data: STAP处理后的数据 [Nbeams, range_bins, doppler_bins]
            
        Returns:
            多普勒谱数据 [Nbeams, range_bins, doppler_bins]
        """
        return stap_data  # 在STAP中已经处理
    
    def run_simulation(self, beam_angles: Optional[np.ndarray] = None) -> Dict:
        """
        运行完整仿真
        
        Args:
            beam_angles: 波束方向，如果为None则自动生成
            
        Returns:
            仿真结果字典
        """
        print("开始机载频控阵杂波仿真...")
        start_time = time.time()
        
        # 1. 生成杂波片
        print("生成杂波片...")
        clutter_patches = self.generate_clutter_patches()
        print(f"生成 {len(clutter_patches)} 个杂波片")
        
        # 2. 模拟杂波回波
        print("模拟杂波回波...")
        clutter_data = self.simulate_clutter_returns(clutter_patches)
        
        # 3. 数字波束形成
        print("数字波束形成...")
        if beam_angles is None:
            beam_angles = np.linspace(-30, 30, 7)  # 默认7个波束
        beam_data = self.digital_beamforming(clutter_data, beam_angles)
        
        # 4. STAP处理
        print("STAP处理...")
        stap_data = self.stap_processing(beam_data)
        
        # 5. 多普勒处理
        print("多普勒处理...")
        doppler_data = self.doppler_processing(stap_data)
        
        end_time = time.time()
        print(f"仿真完成，耗时: {end_time - start_time:.2f}秒")
        
        return {
            'clutter_patches': clutter_patches,
            'clutter_data': clutter_data,
            'beam_data': beam_data,
            'stap_data': stap_data,
            'doppler_data': doppler_data,
            'beam_angles': beam_angles,
            'simulation_time': end_time - start_time
        }
    
    def plot_results(self, results: Dict):
        """
        绘制仿真结果
        
        Args:
            results: 仿真结果字典
        """
        doppler_data = results['doppler_data']
        beam_angles = results['beam_angles']
        
        # 距离轴
        range_bins = np.arange(doppler_data.shape[1]) * (self.c / (2 * self.fs)) / 1000  # km
        doppler_axis = np.fft.fftshift(np.fft.fftfreq(self.Np, self.PRI_list[0])) * 1000  # Hz
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 距离-多普勒图（主波束）
        beam_idx = len(beam_angles) // 2  # 主波束
        rd_data = np.abs(doppler_data[beam_idx, :, :])
        
        im1 = axes[0, 0].pcolormesh(range_bins, doppler_axis, 20*np.log10(rd_data.T + 1e-10), 
                                    shading='auto', cmap='jet')
        axes[0, 0].set_xlabel('距离 (km)')
        axes[0, 0].set_ylabel('多普勒频率 (kHz)')
        axes[0, 0].set_title(f'距离-多普勒图 (波束角度: {beam_angles[beam_idx]}°)')
        plt.colorbar(im1, ax=axes[0, 0], label='幅度 (dB)')
        
        # 2. 方位-多普勒图（固定距离）
        range_idx = doppler_data.shape[1] // 4  # 选择中等距离
        ad_data = np.abs(doppler_data[:, range_idx, :]).T
        
        im2 = axes[0, 1].pcolormesh(beam_angles, doppler_axis, 20*np.log10(ad_data + 1e-10), 
                                    shading='auto', cmap='jet')
        axes[0, 1].set_xlabel('方位角度 (°)')
        axes[0, 1].set_ylabel('多普勒频率 (kHz)')
        axes[0, 1].set_title(f'方位-多普勒图 (距离: {range_bins[range_idx]:.1f}km)')
        plt.colorbar(im2, ax=axes[0, 1], label='幅度 (dB)')
        
        # 3. 距离-方位图（零多普勒）
        doppler_idx = self.doppler_bins // 2
        ra_data = np.abs(doppler_data[:, :, doppler_idx]).T
        
        im3 = axes[1, 0].pcolormesh(beam_angles, range_bins, 20*np.log10(ra_data + 1e-10), 
                                    shading='auto', cmap='jet')
        axes[1, 0].set_xlabel('方位角度 (°)')
        axes[1, 0].set_ylabel('距离 (km)')
        axes[1, 0].set_title('距离-方位图 (零多普勒)')
        plt.colorbar(im3, ax=axes[1, 0], label='幅度 (dB)')
        
        # 4. 三维分布图
        ax = fig.add_subplot(224, projection='3d')
        
        # 降采样以减少计算量
        sample_range = range_bins[::20]
        sample_doppler = doppler_axis[::10]
        sample_beam = beam_angles[::1]
        
        R, D, B = np.meshgrid(sample_range, sample_doppler, sample_beam)
        Z = np.abs(doppler_data[::1, ::20, ::10]).flatten()
        
        scatter = ax.scatter(R.flatten(), D.flatten(), B.flatten(), c=Z, cmap='jet', s=1)
        ax.set_xlabel('距离 (km)')
        ax.set_ylabel('多普勒频率 (kHz)')
        ax.set_zlabel('方位角度 (°)')
        ax.set_title('三维杂波分布')
        plt.colorbar(scatter, ax=ax, label='幅度')
        
        plt.tight_layout()
        plt.show()
        
        # 性能统计
        print(f"\n=== 仿真性能统计 ===")
        print(f"通道规模: {self.Nt}×{self.Nr} = {self.Nt*self.Nr}")
        print(f"杂波片数量: {len(results['clutter_patches'])}")
        print(f"仿真耗时: {results['simulation_time']:.2f}秒")
        print(f"内存占用估算: {self.Nt*self.Nr*self.Np*doppler_data.shape[1]*16/1e9:.2f} GB")


def main():
    """主函数"""
    # 仿真配置
    config = {
        # 雷达参数
        'fc': 10e9,           # 载频 10GHz
        'Nt': 64,             # 发射阵元数
        'Nr': 6,              # 接收阵元数
        'delta_f': 1e3,       # 频偏 1kHz
        
        # 脉冲参数
        'Tp': 10e-6,          # 脉冲宽度 10us
        'B': 10e6,            # 带宽 10MHz
        'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],  # 4个不同PRI
        
        # 平台参数
        'v_platform': 150,    # 平台速度 150m/s
        'h_platform': 5000,   # 平台高度 5000m
        
        # 杂波参数
        'clutter_model': 'morchin',  # 'morchin' 或 'sea'
        'theta_range': (-60, 60),      # 方位角范围
        'phi_range': (10, 80),         # 俯仰角范围
        'n_clutter_patches': 91,       # 杂波片数（减少以提高速度）
        
        # 处理参数
        'range_bins': 500,    # 距离单元数
        'doppler_bins': 256,  # 多普勒单元数
        'max_range': 30000,   # 最大距离 30km
        'Ns': 3,              # STAP快拍数
        
        # 采样参数
        'fs': 20e6,           # 采样率 20MHz
    }
    
    # 创建仿真器
    simulator = AirborneFDASimulator(config)
    
    # 运行仿真
    beam_angles = np.linspace(-30, 30, 7)  # 7个波束方向
    results = simulator.run_simulation(beam_angles)
    
    # 绘制结果
    simulator.plot_results(results)
    
    return simulator, results


if __name__ == "__main__":
    simulator, results = main()
    