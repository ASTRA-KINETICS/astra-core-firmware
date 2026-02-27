/**
 * @file main.cpp
 * @brief Astra Kinetics RC1 Dev Board (STM32WB55) Main Execution Loop
 * @status TRL 4 (HIL Precursor)
 */

#include "FreeRTOS.h"
#include "task.h"
#include "vla_inference.h"
#include "rf_sensing.h"
#include "motor_control.h"

// System Configuration
#define CONTROL_LOOP_FREQ_HZ 400
#define LOOP_DELAY_MS (1000 / CONTROL_LOOP_FREQ_HZ)

// Global State Vectors
float current_rf_state[128]; // Compressed RF measurements
float torque_commands[4];    // Output to ESCs

void vControlLoopTask(void *pvParameters) {
    TickType_t xLastWakeTime = xTaskGetTickCount();

    while (1) {
        // 1. Acquire Compressed Data (via M0+ Coprocessor)
        RFSensor_FetchData(current_rf_state);

        // 2. Execute VLA Inference (Physics-Informed Neural Net)
        // This is the C++ port of our Python PINN model
        VLA_ExecuteInference(current_rf_state, torque_commands);

        // 3. Actuate (Send to Electronic Speed Controllers)
        MotorCtrl_SetTorques(torque_commands);

        // 4. Ensure deterministic 400Hz execution
        vTaskDelayUntil(&xLastWakeTime, pdMS_TO_TICKS(LOOP_DELAY_MS));
    }
}

int main(void) {
    // Hardware Initialization
    SystemClock_Config();
    RFSensor_Init();
    MotorCtrl_Init();
    VLA_InitModelWeights(); // Load pre-trained weights from Flash

    // Create the high-priority control task
    xTaskCreate(vControlLoopTask, "ControlLoop", 2048, NULL, configMAX_PRIORITIES - 1, NULL);

    // Start the RTOS Scheduler
    vTaskStartScheduler();

    while (1) {} // Should never reach here
}