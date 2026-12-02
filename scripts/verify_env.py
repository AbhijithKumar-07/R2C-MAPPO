"""
Verification script for Communication-Efficient MARL Environment.
Tests all core computational, simulation, and backend dependencies.
"""

import sys
import platform


def test_python_and_platform():
    print(f"[*] Python Version: {platform.python_version()}")
    print(f"[*] OS / Platform: {platform.system()} {platform.release()}")
    assert sys.version_info >= (3, 10), "Python 3.10 or higher required."
    print("  -> Python environment OK.")


def test_torch():
    import torch
    print(f"[*] PyTorch Version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_avail else "CPU"
    print(f"[*] Compute Device: {device_name} (CUDA Available: {cuda_avail})")

    # Quick tensor test
    x = torch.randn(10, 64)
    w = torch.randn(64, 32)
    y = torch.matmul(x, w)
    assert y.shape == (10, 32), "Tensor multiplication failed."
    print("  -> PyTorch tensor operations OK.")


def test_scientific_stack():
    import numpy as np
    import scipy
    import pandas as pd
    print(f"[*] NumPy: {np.__version__}, SciPy: {scipy.__version__}, Pandas: {pd.__version__}")
    a = np.array([1.0, 2.0, 3.0])
    assert a.mean() == 2.0, "NumPy computation failed."
    print("  -> Scientific computing stack OK.")


def test_gym_and_pettingzoo():
    import gymnasium as gym
    import pettingzoo
    print(f"[*] Gymnasium: {gym.__version__}, PettingZoo: {pettingzoo.__version__}")
    print("  -> RL environment packages OK.")


def test_backend_stack():
    import fastapi
    import pydantic
    import sqlalchemy
    import websockets
    print(f"[*] FastAPI: {fastapi.__version__}, Pydantic: {pydantic.__version__}, SQLAlchemy: {sqlalchemy.__version__}")
    print("  -> Backend web & database stack OK.")


def main():
    print("=" * 60)
    print("COMMUNICATION-EFFICIENT MARL: ENVIRONMENT VERIFICATION")
    print("=" * 60)
    test_python_and_platform()
    test_torch()
    test_scientific_stack()
    test_gym_and_pettingzoo()
    test_backend_stack()
    print("=" * 60)
    print("ALL ENVIRONMENT DEPENDENCIES VERIFIED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()

