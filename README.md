# 机载频控阵杂波仿真系统

这是一个完整的机载频控阵(FDA)杂波仿真系统，支持高效的信号处理和STAP算法实现。

## 主要功能

1. **机载动平台的2D频控阵通道级发射信号生成**
   - 支持64×6通道量级的高效计算
   - 发射相位可加载权重
   - 频偏可配置

2. **多PRI脉冲信号**
   - 支持1组4个不同PRI解模糊
   - 线性调频脉冲信号

3. **4π空间杂波建模**
   - Morchin杂波模型
   - 海杂波模型
   - 杂波片返回仿真

4. **接收信号处理**
   - 数字下变频到基带
   - 接收多波束形成
   - FDA专用信号处理

5. **STAP处理**
   - 空时自适应处理
   - 杂波的距离-多普勒-方位角度分布
   - 高效矩阵运算

## 文件结构

```
├── airborne_fda_clutter_simulator.py  # 主仿真程序
├── fda_performance_benchmark.py       # 性能基准测试
├── fda_demo.py                       # 演示程序
├── requirements.txt                  # 依赖包列表
└── README.md                         # 说明文档
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 基本使用示例

```python
from airborne_fda_clutter_simulator import AirborneFDASimulator
import numpy as np

# 配置仿真参数
config = {
    'fc': 10e9,                    # 载频 10GHz
    'Nt': 64,                      # 发射阵元数
    'Nr': 6,                       # 接收阵元数
    'delta_f': 1e3,                # 频偏 1kHz
    'Tp': 10e-6,                   # 脉冲宽度 10us
    'B': 10e6,                     # 带宽 10MHz
    'PRI_list': [1e-3, 1.1e-3, 1.2e-3, 1.3e-3],  # 4个不同PRI
    'v_platform': 150,             # 平台速度 150m/s
    'h_platform': 5000,            # 平台高度 5000m
    'clutter_model': 'morchin',    # 杂波模型
    'max_range': 30000,            # 最大距离 30km
}

# 创建仿真器
simulator = AirborneFDASimulator(config)

# 运行仿真
beam_angles = np.linspace(-30, 30, 7)  # 7个波束方向
results = simulator.run_simulation(beam_angles)

# 绘制结果
simulator.plot_results(results)
```

### 运行演示程序

```bash
python fda_demo.py
```

演示程序包含：
- 基本FDA杂波仿真演示
- 性能对比演示
- 杂波模型对比演示
- PRI解模糊演示

### 性能基准测试

```bash
python fda_performance_benchmark.py
```

## 配置参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| fc | 载频 (Hz) | 10e9 |
| Nt | 发射阵元数 | 64 |
| Nr | 接收阵元数 | 6 |
| delta_f | 频偏 (Hz) | 1e3 |
| Tp | 脉冲宽度 (s) | 10e-6 |
| B | 带宽 (Hz) | 10e6 |
| PRI_list | PRI列表 (s) | [1e-3, 1.1e-3, 1.2e-3, 1.3e-3] |
| v_platform | 平台速度 (m/s) | 150 |
| h_platform | 平台高度 (m) | 5000 |
| clutter_model | 杂波模型 | 'morchin' |
| theta_range | 方位角范围 (度) | (-90, 90) |
| phi_range | 俯仰角范围 (度) | (0, 90) |
| n_clutter_patches | 杂波片数 | 181 |
| max_range | 最大距离 (m) | 50000 |
| Ns | STAP快拍数 | 3 |
| fs | 采样率 (Hz) | 20e6 |

## 性能优化

系统支持多种优化策略：

1. **向量化计算** - 使用NumPy的高效矩阵运算
2. **分块处理** - 大数据集分块处理降低内存需求
3. **并行计算** - 支持多进程并行处理
4. **Numba加速** - 使用JIT编译加速关键计算

### 性能指标

- **64×6通道系统**：完整仿真约2-5秒
- **内存需求**：约500MB-2GB（取决于配置）
- **支持规模**：最大支持256×12通道

## 输出结果

仿真系统提供以下输出：

1. **距离-多普勒图** - 显示不同距离的多普勒分布
2. **方位-多普勒图** - 显示不同方位角的多普勒特性
3. **距离-方位图** - 显示零多普勒的空域分布
4. **三维杂波分布** - 距离-多普勒-方位的完整分布

## 杂波模型

### Morchin模型
适用于地面杂波建模，考虑地形和擦地角影响：
```python
sigma0 = 0.1 * sin(θ_graze)^2 / (θ_graze + 0.01)^2
```

### 海杂波模型
基于GIT模型的海面杂波建模：
```python
sigma0 = 1e-3 * wind_speed^2 * exp(-θ_graze / 0.1)
```

## 技术特点

1. **高效算法** - 优化的STAP算法实现
2. **模块化设计** - 清晰的代码结构，易于扩展
3. **完整流程** - 从信号生成到结果可视化的完整链路
4. **性能可调** - 支持不同规模的仿真需求

## 扩展功能

系统支持以下扩展：

1. **自定义杂波模型** - 可添加新的杂波模型
2. **不同的波形设计** - 支持相位编码、频率编码等
3. **实时处理** - 可扩展为实时处理系统
4. **硬件加速** - 支持GPU加速计算

## 注意事项

1. 大规模仿真可能需要较大内存，建议适当调整参数
2. 首次运行可能需要编译Numba代码，会稍慢
3. 结果可视化需要matplotlib支持

## 技术支持

如有问题或建议，请检查：
1. 依赖包是否正确安装
2. Python版本是否兼容（建议3.8+）
3. 系统内存是否充足