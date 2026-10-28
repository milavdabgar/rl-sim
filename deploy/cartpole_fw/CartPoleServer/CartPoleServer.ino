// Cart-pole rig firmware (Arduino Nano, TMC2209 at 1/8 microstepping, AS5600 on the pole axis, two limit switches).
// Derived from deploy/rotary_pendulum_fw/LowLevelServer (same command bytes where they mean the same thing, same
// 500 Hz sampler and pole-angle accumulator); host side: deploy/cartpole_fw/host.py. Sim twin:
// rlsim/cartpole_rig_env.py, whose soft-limit rule (soft_limit_accel) this file implements.
//
// Differences from the pendulum firmware:
//   - linear units (m, m/s, m/s^2) and no sign flips: x > 0 is the cart's +step direction;
//   - xdot is the stepper's own current speed (exact, no lag), as in the sim's observation;
//   - the soft limit runs every sample (500 Hz), not only on SET_ACCEL, so the cart brakes even if the host stops
//     talking; a host silent for 100 ms while engaged also brakes the cart to rest;
//   - limit switches (normally closed, so a broken wire reads as pressed) cut the motor and latch a fault;
//   - CMD_HOME finds the - switch and defines x = 0 at the rail centre. Nothing moves under SET_ACCEL until homed.
//
// State (CMD_GET_STATE): uint32 t_us, float x_m, float pole_rad (since tare, hanging = 0), float xdot_m_s,
// float pole_vel_rad_s, uint8 flags = engaged | fault_min << 1 | fault_max << 2 | homed << 3 | braking << 4.
// 21 bytes, little-endian.

#include <FastAccelStepper.h>
#include <AS5600.h>
#include <Wire.h>

const long BAUD_RATE = 2000000;

#define CMD_READY 0x01
#define CMD_GET_STATE 0x02
#define CMD_SET_ACCEL 0x03          // + float32 cart acceleration, m/s^2
#define CMD_ENGAGE_MOTOR 0x04
#define CMD_DISENGAGE_MOTOR 0x05
#define CMD_TARE_PENDULUM 0x06      // pole angle = 0 now (do it with the pole hanging at rest)
#define CMD_HOME 0x09               // acks 0x09 when the cart is homed and back at the centre, 0xEE on failure

#define DIR_PIN 2
#define STEP_PIN 9                  // Timer1 OC1A, required by FastAccelStepper on the ATmega328
#define ENABLE_PIN 5
#define SW_MIN_PIN 3                // limit switch at the - end, NC to GND, INPUT_PULLUP: HIGH = pressed or broken
#define SW_MAX_PIN 4

// 20T GT2 pulley = 40 mm per turn; TMC2209 standalone with MS1 = MS2 = LOW is 1/8: 1600 steps per turn.
const float STEPS_PER_M = 1600.0f / 0.040f;                 // 40000

// rlsim/cartpole_rig_env.py, track "rail": switches 162 mm from the centre, soft limit 147 mm.
const float X_SWITCH_M = 0.1623f;
const float X_SOFT_M = 0.1473f;
const float MAX_VEL_M_S = 0.8f;                             // MAX_VEL
const float MAX_ACCEL_M_S2 = 15.0f;                         // MAX_ACCEL, also the soft-limit braking rate
const float HOME_VEL_M_S = 0.03f;
const float HOME_ACCEL_M_S2 = 0.5f;
const uint32_t HOST_TIMEOUT_US = 100000;

const int32_t SOFT_STEPS = (int32_t)(X_SOFT_M * STEPS_PER_M);
const int32_t SWITCH_STEPS = (int32_t)(X_SWITCH_M * STEPS_PER_M);
const int32_t MAX_ACCEL_STEPS = (int32_t)(MAX_ACCEL_M_S2 * STEPS_PER_M);
const uint32_t MIN_STEP_US = (uint32_t)(1.0e6f / (MAX_VEL_M_S * STEPS_PER_M));        // 31 us = 32 kHz
const uint32_t HOME_STEP_US = (uint32_t)(1.0e6f / (HOME_VEL_M_S * STEPS_PER_M));

// pole sampler, as in LowLevelServer
const uint16_t SAMPLE_PERIOD_US = 2000;
const uint8_t BUFFER_SIZE = 16;
const uint8_t VEL_WINDOW = 5;
const long PEN_RAW_MAX_DELTA_LSB = 500;

static float pen_rad_buf[BUFFER_SIZE];
static uint32_t time_us_buf[BUFFER_SIZE];
static uint8_t buf_head = 0;
static bool buf_filled = false;
static uint32_t last_sample_us = 0;
static long pen_raw_prev = -1;
static float pen_position_rad = 0.0f;

FastAccelStepperEngine engine = FastAccelStepperEngine();
FastAccelStepper *stepper = NULL;
AS5600 as5600;

enum HomeState { HOME_IDLE, HOME_SEEK, HOME_CENTRE };
bool motor_engaged = false, homed = false, braking = false, fault_min = false, fault_max = false;
HomeState home_state = HOME_IDLE;
uint32_t last_cmd_us = 0;

void sampleState();
void safety();
void handleCommand();
void sendState();

void setup()
{
    Serial.begin(BAUD_RATE);
    Wire.begin();
    Wire.setClock(400000);
    as5600.begin();
    pinMode(SW_MIN_PIN, INPUT_PULLUP);
    pinMode(SW_MAX_PIN, INPUT_PULLUP);

    engine.init();
    stepper = engine.stepperConnectToPin(STEP_PIN);
    if (!stepper) { while (true) {} }
    stepper->setDirectionPin(DIR_PIN);
    stepper->setEnablePin(ENABLE_PIN);
    stepper->setAutoEnable(false);
    if (stepper->setSpeedInUs(MIN_STEP_US) != 0) { while (true) {} }
    stepper->setForwardPlanningTimeInMs(8);                 // LowLevelServer: cuts ~20 ms of command lag
    stepper->disableOutputs();

    while (!Serial) {}
    while (!as5600.detectMagnet()) { delay(500); }
    last_sample_us = micros();
}

void loop()
{
    uint32_t now_us = micros();
    if ((uint32_t)(now_us - last_sample_us) >= SAMPLE_PERIOD_US)
    {
        last_sample_us = now_us;
        sampleState();
        safety();
    }
    if (Serial.available() > 0) handleCommand();
}

float speedStepsPerS() { return stepper->getCurrentSpeedInMilliHz() * 1e-3f; }

void cutMotor()
{
    motor_engaged = false;
    homed = false;
    braking = false;
    home_state = HOME_IDLE;
    stepper->forceStop();
    stepper->disableOutputs();
}

void brakeToRest()
{
    stepper->setAcceleration(MAX_ACCEL_STEPS);
    stepper->stopMove();                                    // decelerates at the acceleration just set
}

// The sim's soft_limit_accel(): brake at MAX_ACCEL once the stopping distance reaches the soft limit; refuse to push
// outward while resting on it. Returns the acceleration to apply (steps/s^2) and sets `braking`, in which case the
// caller brakes with stopMove() so the cart comes to rest instead of reversing.
int32_t softLimit(int32_t accel)
{
    float v = speedStepsPerS();
    int32_t pos = stepper->getCurrentPosition();
    if (v == 0.0f)
    {
        braking = false;
        if ((pos >= SOFT_STEPS && accel > 0) || (pos <= -SOFT_STEPS && accel < 0)) return 0;
        return accel;
    }
    float s = v > 0 ? 1.0f : -1.0f;
    if (v * v / (2.0f * MAX_ACCEL_STEPS) >= (float)SOFT_STEPS - s * pos)
    {
        braking = true;
        return (int32_t)(-s * MAX_ACCEL_STEPS);
    }
    braking = false;
    return accel;
}

void safety()
{
    bool sw_min = digitalRead(SW_MIN_PIN) == HIGH, sw_max = digitalRead(SW_MAX_PIN) == HIGH;
    if (home_state == HOME_SEEK && sw_min)
    {
        stepper->forceStop();
        stepper->setCurrentPosition(-SWITCH_STEPS);
        stepper->setSpeedInUs(HOME_STEP_US);
        stepper->setAcceleration((int32_t)(HOME_ACCEL_M_S2 * STEPS_PER_M));
        stepper->moveTo(0);
        home_state = HOME_CENTRE;
        return;
    }
    if (home_state == HOME_CENTRE)
    {
        if (sw_max) { cutMotor(); fault_max = true; Serial.write(0xEE); return; }
        if (!stepper->isRunning())
        {
            stepper->setSpeedInUs(MIN_STEP_US);
            home_state = HOME_IDLE;
            homed = true;
            Serial.write(CMD_HOME);
        }
        return;
    }
    if ((sw_min && home_state != HOME_SEEK) || sw_max)
    {
        if (motor_engaged || home_state != HOME_IDLE) Serial.write(0xEE);
        fault_min |= sw_min;
        fault_max |= sw_max;
        cutMotor();
        return;
    }
    if (!motor_engaged || !homed || home_state != HOME_IDLE) return;
    if ((uint32_t)(micros() - last_cmd_us) > HOST_TIMEOUT_US)
    {
        if (stepper->isRunning()) brakeToRest();
        return;
    }
    // between host commands the planner holds the last acceleration, so re-check the soft limit at 500 Hz
    softLimit(0);
    if (braking) brakeToRest();
}

void sampleState()
{
    long raw = as5600.rawAngle();
    if (pen_raw_prev < 0) pen_raw_prev = raw;
    else
    {
        long delta = raw - pen_raw_prev;
        if (delta > 2048) delta -= 4096;
        if (delta < -2048) delta += 4096;
        if (delta <= PEN_RAW_MAX_DELTA_LSB && delta >= -PEN_RAW_MAX_DELTA_LSB)   // else an I2C glitch: skip
        {
            pen_position_rad += (float)delta * ((2.0f * PI) / 4096.0f);
            pen_raw_prev = raw;
        }
    }
    pen_rad_buf[buf_head] = pen_position_rad;
    time_us_buf[buf_head] = last_sample_us;
    buf_head = (buf_head + 1) % BUFFER_SIZE;
    if (buf_head == 0) buf_filled = true;
}

bool readFloat(float *f)
{
    Serial.setTimeout(5);
    size_t n = Serial.readBytes((char *)f, sizeof(float));
    Serial.setTimeout(1000);
    return n == sizeof(float);
}

void handleCommand()
{
    uint8_t command = Serial.read();
    switch (command)
    {
    case CMD_READY:
        Serial.write(CMD_READY);
        break;

    case CMD_GET_STATE:
        sendState();
        break;

    case CMD_SET_ACCEL:
    {
        float a;
        if (!readFloat(&a)) break;
        last_cmd_us = micros();
        if (!motor_engaged || !homed || home_state != HOME_IDLE) break;
        int32_t acc = softLimit((int32_t)(a * STEPS_PER_M));
        if (braking) brakeToRest();                         // to rest, not reversing: the sim's braking ends at v = 0
        else stepper->moveByAcceleration(acc, true);
        break;
    }

    case CMD_ENGAGE_MOTOR:
        if (digitalRead(SW_MIN_PIN) == HIGH || digitalRead(SW_MAX_PIN) == HIGH) break;   // move it off the switch first
        fault_min = fault_max = false;
        motor_engaged = true;
        last_cmd_us = micros();
        stepper->enableOutputs();
        stepper->moveByAcceleration(0, true);
        break;

    case CMD_DISENGAGE_MOTOR:
        cutMotor();
        break;

    case CMD_TARE_PENDULUM:
        noInterrupts();
        {
            float offset = pen_position_rad;
            for (uint8_t i = 0; i < BUFFER_SIZE; i++) pen_rad_buf[i] -= offset;
            pen_position_rad = 0.0f;
        }
        interrupts();
        Serial.write(CMD_TARE_PENDULUM);
        break;

    case CMD_HOME:
        if (!motor_engaged) { Serial.write(0xEE); break; }
        homed = false;
        stepper->setSpeedInUs(HOME_STEP_US);
        stepper->setAcceleration((int32_t)(HOME_ACCEL_M_S2 * STEPS_PER_M));
        stepper->runBackward();
        home_state = HOME_SEEK;
        break;

    default:
        break;
    }
}

void sendState()
{
    uint8_t newest = (uint8_t)((buf_head + BUFFER_SIZE - 1) % BUFFER_SIZE);
    uint32_t t = time_us_buf[newest];
    float x = stepper->getCurrentPosition() / STEPS_PER_M;
    float xdot = speedStepsPerS() / STEPS_PER_M;
    float pole = pen_rad_buf[newest], pole_vel = 0.0f;
    uint8_t n = buf_filled ? BUFFER_SIZE : buf_head;
    if (n >= VEL_WINDOW)
    {
        uint8_t oldest = (uint8_t)((buf_head + BUFFER_SIZE - VEL_WINDOW) % BUFFER_SIZE);
        float dt = (float)((uint32_t)(time_us_buf[newest] - time_us_buf[oldest])) * 1e-6f;
        if (dt > 0) pole_vel = (pen_rad_buf[newest] - pen_rad_buf[oldest]) / dt;
    }
    uint8_t flags = motor_engaged | (fault_min << 1) | (fault_max << 2) | (homed << 3) | (braking << 4);
    Serial.write((byte *)&t, 4);
    Serial.write((byte *)&x, 4);
    Serial.write((byte *)&pole, 4);
    Serial.write((byte *)&xdot, 4);
    Serial.write((byte *)&pole_vel, 4);
    Serial.write(flags);
}
