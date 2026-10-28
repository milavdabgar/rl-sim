#ifndef STEPPER_UTILS_H
#define STEPPER_UTILS_H

#include <Arduino.h>   // PI, round()
#include <stdint.h>

// rl-sim: the one place microstepping is set (upstream hard-coded 1600 here while LowLevelServer.ino used 16).
// 16 = TMC2209 with MS1 = MS2 = HIGH; 8 = DRV8825-style 1/8.
const int MICROSTEPS = 16;
const long STEPS_PER_REVOLUTION = 200L * MICROSTEPS;

// `int` is 16-bit on AVR -- anything beyond +-32767 steps would silently wrap. Use int32_t end-to-end so the
// conversion helpers match FastAccelStepper's int32_t step counts.

float stepsToDegrees(int32_t steps)
{
  return (steps / float(STEPS_PER_REVOLUTION)) * 360.0;
}

float stepsToRadians(int32_t steps)
{
  return (steps / float(STEPS_PER_REVOLUTION)) * (2 * PI);
}

int32_t degreesToSteps(float degrees)
{
  return (int32_t)round((degrees / 360.0) * STEPS_PER_REVOLUTION);
}

int32_t radiansToSteps(float radians)
{
  return (int32_t)round((radians / (2 * PI)) * STEPS_PER_REVOLUTION);
}

#endif
