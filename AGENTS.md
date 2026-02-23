# AGENTS.md - FDA and Phased Array Clutter Simulation System

## Overview

This repository contains a comprehensive Frequency Diverse Array (FDA) and Phased Array (PA) clutter simulation system for airborne radar applications. The system supports high-performance signal processing, STAP algorithms, and both CPU and GPU acceleration.

## Build/Lint/Test Commands

### Quick Test Commands
```bash
# Quick verification of core functionality
python quick_verify.py                    # Basic FDA system verification
python quick_verify_gpu.py                # GPU-accelerated system verification
python quick_test_phased_array.py        # Phased array quick test

# Single test execution
python test_fda_system.py                 # Full system test suite
python test_gpu_system.py                 # GPU system test suite
```

### Demo and Example Commands
```bash
# Run complete demonstrations
python fda_demo.py                        # FDA system demo
python phased_array_examples.py          # Phased array examples
python phased_array_interface.py          # Interface examples
```

### Performance Benchmarking
```bash
# Performance testing
python fda_performance_benchmark_simple.py   # Simple performance benchmark
python fda_performance_benchmark.py          # Full performance benchmark
```

### Installation and Setup
```bash
# Install core dependencies
pip install -r requirements.txt

# Install GPU support (optional)
pip install -r requirements_gpu.txt
pip install cupy-cuda11x
```

## Code Style Guidelines

### Import Structure and Order
```python
# Standard library imports first
import time
import warnings

# Scientific computing imports
import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from scipy.constants import c, pi

# Optional GPU imports with proper error handling
try:
    import cupy as cp
    import cupyx.scipy.fft as cufft
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# Local imports last
from your_module import YourClass
```

### Type Hints and Documentation
```python
from typing import Tuple, Dict, Optional, List, Union

def your_function(
    param1: np.ndarray,
    param2: int,
    config: Optional[Dict] = None
) -> Tuple[np.ndarray, float]:
    """
    Brief description of function purpose.
    
    Args:
        param1: Description of param1
        param2: Description of param2
        config: Optional configuration dictionary
    
    Returns:
        Tuple containing processed array and performance metric
    """
    # Implementation
```

### Class Structure
```python
class YourClass:
    """
    Brief class description.
    
    Attributes:
        attribute1: Description
        attribute2: Description
    
    Methods:
        method1: Description
        method2: Description
    """
    
    def __init__(self, config: Dict) -> None:
        """Initialize class with configuration."""
        self.config = config
        self._initialize_attributes()
        self._validate_configuration()
    
    def _initialize_attributes(self) -> None:
        """Initialize class attributes from config."""
        pass
    
    def _validate_configuration(self) -> None:
        """Validate configuration parameters."""
        pass
```

### Naming Conventions

#### Variables and Functions
- Use `snake_case` for variables and functions
- Use descriptive names, avoid single letters except for loop indices
- Constants in `UPPER_SNAKE_CASE`

```python
# Good
sampling_rate = 20e6
max_range_km = 50.0
def calculate_doppler_shift(velocity: float, wavelength: float) -> float:
    pass

# Avoid
sr = 20e6
mr = 50.0
def calc_ds(v: float, w: float) -> float:
    pass
```

#### Class Names
- Use `PascalCase` for classes
- Descriptive names that indicate purpose

```python
# Good
class PhasedArrayClutterAnalyzer:
class FrequencyDiverseArraySimulator:

# Avoid
class PA:
class FDA:
```

#### File Names
- Use `snake_case.py` for module files
- Use descriptive names matching main class

### Error Handling Guidelines

#### GPU/CPU Fallback Pattern
```python
def compute_with_gpu_fallback(data: np.ndarray) -> np.ndarray:
    """Computation with automatic CPU fallback."""
    try:
        if GPU_AVAILABLE and self.use_gpu:
            return self._gpu_computation(data)
        else:
            return self._cpu_computation(data)
    except Exception as e:
        print(f"[GPU] GPU computation failed, falling back to CPU: {e}")
        return self._cpu_computation(data)
```

#### Input Validation
```python
def process_signal(signal: np.ndarray, fs: float) -> np.ndarray:
    """Process signal with input validation."""
    if not isinstance(signal, np.ndarray):
        raise TypeError("Signal must be a numpy array")
    
    if signal.ndim != 1:
        raise ValueError("Signal must be 1-dimensional")
    
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive")
    
    # Processing logic
```

#### Configuration Validation
```python
def _validate_config(self, config: Dict) -> None:
    """Validate configuration parameters."""
    required_params = ['fc', 'Nt', 'Nr']
    
    for param in required_params:
        if param not in config:
            raise ValueError(f"Required parameter '{param}' missing")
    
    if config.get('Nt', 0) <= 0 or config.get('Nr', 0) <= 0:
        raise ValueError("Array dimensions must be positive")
```

### Performance Guidelines

#### Vectorization
```python
# Good - Vectorized operation
result = np.sum(data * weights, axis=1)

# Avoid - Python loops
result = []
for i in range(len(data)):
    result.append(np.sum(data[i] * weights[i]))
```

#### Memory Efficiency
```python
# Use generators for large datasets
def process_large_dataset(data_path: str):
    """Process large dataset efficiently."""
    for chunk in self._chunked_reader(data_path):
        yield self._process_chunk(chunk)

# Pre-allocate arrays
results = np.zeros((n_samples, n_features), dtype=complex)
```

#### GPU Usage Pattern
```python
def _to_gpu(self, array: np.ndarray) -> Union[np.ndarray, 'cp.ndarray']:
    """Convert array to GPU if available."""
    if self.use_gpu and GPU_AVAILABLE:
        return cp.asarray(array)
    return array

def _to_cpu(self, array: Union[np.ndarray, 'cp.ndarray']) -> np.ndarray:
    """Convert array from GPU if needed."""
    if self.use_gpu and GPU_AVAILABLE and hasattr(array, 'get'):
        return cp.asnumpy(array)
    return array
```

### Documentation Standards

#### Docstring Format
```python
def complex_analysis_function(
    data: np.ndarray,
    params: Dict,
    method: str = 'default'
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Perform complex analysis on radar data.
    
    This function implements advanced signal processing algorithms
    for radar clutter analysis with multiple processing methods.
    
    Args:
        data: Input radar data matrix of shape (n_samples, n_channels)
        params: Dictionary containing processing parameters:
            - 'threshold': Detection threshold (default: 0.1)
            - 'window_size': Size of analysis window (default: 64)
        method: Processing method ('default', 'advanced', 'fast')
            - 'default': Standard processing (recommended)
            - 'advanced': High-accuracy processing (slower)
            - 'fast': Fast processing (lower accuracy)
    
    Returns:
        Tuple containing:
        - Processed data array of shape (n_samples, n_features)
        - Analysis results dictionary with keys:
            - 'snr_improvement': SNR improvement in dB
            - 'processing_time': Processing time in seconds
            - 'quality_score': Quality assessment score (0-1)
    
    Raises:
        ValueError: If data is empty or method is invalid
        TypeError: If input types are incorrect
    
    Example:
        >>> data = np.random.randn(1000, 8)
        >>> params = {'threshold': 0.05, 'window_size': 32}
        >>> result, metrics = complex_analysis_function(data, params, 'advanced')
        >>> print(f"SNR improvement: {metrics['snr_improvement']:.2f} dB")
    """
    # Implementation
```

#### Class Documentation
```python
class RadarSignalProcessor:
    """
    Advanced radar signal processing with STAP capabilities.
    
    This class provides comprehensive radar signal processing including:
    - Space-Time Adaptive Processing (STAP)
    - Clutter suppression and target detection
    - Multi-channel beamforming
    - GPU-accelerated computation
    
    Attributes:
        config: Processing configuration dictionary
        gpu_available: Boolean indicating GPU support
        performance_metrics: Dictionary storing performance statistics
    
    Methods:
        process_signal(): Main signal processing pipeline
        apply_stap(): Apply STAP filtering
        beamform(): Perform digital beamforming
        analyze_clutter(): Clutter characterization
    
    Example:
        >>> config = {'Nt': 32, 'Nr': 6, 'use_gpu': True}
        >>> processor = RadarSignalProcessor(config)
        >>> result = processor.process_signal(raw_data)
    """
```

### Testing Guidelines

#### Test Structure
```python
import numpy as np
import unittest
from your_module import YourClass

class TestYourClass(unittest.TestCase):
    """Test cases for YourClass."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_config = {
            'fc': 10e9,
            'Nt': 8,
            'Nr': 4,
            'use_gpu': False  # Force CPU for testing
        }
        self.analyzer = YourClass(self.test_config)
    
    def test_basic_functionality(self):
        """Test basic functionality."""
        result = self.analyzer.basic_method()
        self.assertIsInstance(result, np.ndarray)
        self.assertEqual(result.shape[0], self.test_config['Nt'])
    
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        with self.assertRaises(ValueError):
            self.analyzer.method_with_invalid_input(None)
```

### Logging and Output
```python
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def your_function():
    """Function with proper logging."""
    logger.info("Starting signal processing...")
    
    try:
        result = complex_operation()
        logger.info(f"Processing completed successfully. Shape: {result.shape}")
        return result
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        raise

# Use consistent log messages
logger.info(f"Configuration: {config}")
logger.debug(f"Intermediate result shape: {data.shape}")
logger.warning("GPU not available, using CPU")
logger.error(f"Invalid parameter: {param}")
```

## Repository Organization

### Main Components
- `airborne_fda_simulator.py` - Core FDA simulation engine
- `phased_array_clutter_analyzer.py` - Phased array clutter analysis
- `*_interface.py` - Simplified API interfaces
- `*_benchmark.py` - Performance testing utilities
- `*_demo.py` - Complete demonstration scripts
- `quick_*.py` - Quick verification scripts

### Configuration Management
- Use dictionary-based configuration with default values
- Validate all configuration parameters
- Support both CPU and GPU modes
- Provide clear parameter documentation

### Performance Optimization
- Prioritize vectorized NumPy operations
- Implement GPU acceleration with CuPy
- Use memory-efficient algorithms for large datasets
- Provide performance benchmarking tools

## Development Workflow

1. **Setup**: Install dependencies and run quick tests
2. **Development**: Follow coding guidelines when making changes
3. **Testing**: Run full test suite before committing
4. **Performance**: Use benchmark tools to validate performance
5. **Documentation**: Update docstrings and examples

## Code Quality Standards

- Maintain 100% test coverage for core functionality
- Ensure all public methods have comprehensive docstrings
- Follow consistent naming conventions throughout
- Use type hints for all function signatures
- Implement proper error handling and logging
- Optimize for both readability and performance
- Support both CPU and GPU execution paths