# Astra Kinetics: Resonant Core Firmware & SIL Validation

**Status:** Technology Readiness Level 4 (TRL 4) - Lab Validation
**Target Hardware:** STM32WB55 (Dual-Core ARM Cortex-M4 / Cortex-M0+)

## 1. Overview
This repository contains the foundational logic for the Astra Kinetics **Resonant Core (RC1)** perception co-processor. It demonstrates the translation of our proprietary "Analog-to-Action" architecture from theoretical Python models into deterministic, hard real-time C++ firmware.

## 2. Software-in-the-Loop (SIL) Validation
To prove the mathematical viability of our architecture, the `tests/sil_python_models` directory contains the executable Python environments used to generate the data for our Technical Validation Report.

Evaluators are encouraged to run these scripts to verify:
* `01_compressive_sensing.py`: Demonstrates 99.9% signal recovery from 25% sub-Nyquist sampling via $L_1$ minimization.
* `02_pinn_stability.py`: Proves the "Zero-Hallucination" stability of our Physics-Informed Neural Network (PINN) against Out-of-Distribution (OOD) kinetic shocks.
* `03_vla_sensor_fusion.py`: Demonstrates multi-modal resilience, where the VLA seamlessly falls back on RF data when the optical sensor is blinded by smoke.

## 3. Firmware Architecture (HIL Precursor)
The `src/` directory contains the C++ implementation designed for the STM32WB55.
* **Deterministic Execution:** `main.cpp` utilizes FreeRTOS to guarantee a 400Hz control loop.
* **Edge Inference:** `vla_inference.cpp` executes the PINN matrices natively on the Cortex-M4, ensuring perception-to-action latency remains below 15ms.
* **Hardware Isolation:** The architecture relies on the STM32WB55's Cortex-M0+ to handle RF ingestion asynchronously, preventing radio interrupts from stalling the flight control logic.

## 4. Build Instructions
To compile the C++ firmware (requires ARM GCC Toolchain):
```bash
mkdir build && cd build
cmake -DCMAKE_TOOLCHAIN_FILE=arm-gcc-toolchain.cmake ..
make
```

## **Security Notice**
*This is a sanitized repository authorized for technical due diligence by the Estonian Startup Committee and Defence Tech Denmark. Proprietary Compressive Sensing basis matrices and trained production weights have been omitted.*