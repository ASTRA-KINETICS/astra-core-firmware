# CMakeLists.txt for Astra Kinetics Core Firmware
cmake_minimum_minimum_required(VERSION 3.10)
project(AstraResonantCore VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Specify target hardware definitions
add_definitions(-DSTM32WB55xx)
add_definitions(-DUSE_HAL_DRIVER)

# Include directories
include_directories(
    include/
    Drivers/STM32WBxx_HAL_Driver/Inc/
    Middlewares/Third_Party/FreeRTOS/Source/include/
)

# Source files
set(SOURCES
    src/main.cpp
    src/vla_inference.cpp
    src/rf_sensing.cpp
    src/motor_control.cpp
)

# Create executable
add_executable(${PROJECT_NAME} ${SOURCES})

# Note: In a full build environment, we would link the arm-none-eabi-gcc toolchain here.