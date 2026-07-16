/*
 * Auto Producer - ESP32-S3 firmware
 * -------------------------------------------------------------------------
 * One ESP32-S3 drives two pan-tilt "CamBots" via a PCA9685 servo driver
 * (I2C), commanded by the host. Servo-out only -- there is no sensor input;
 * goal detection is done by the host from the overhead camera instead.
 *
 * This matches modules/esp32_link.py on the host side.
 *
 * Wire protocol over USB serial (115200 baud, newline-delimited):
 *   host -> ESP32, on change:
 *       S0:1500;1:1500;2:1450;3:1600   (channel:pulse_us pairs)
 *   1500us = dead-center = 0 deg pan / 0 deg tilt.
 *
 * PCA9685 is on the default I2C pins (SDA=GPIO8, SCL=GPIO9 on most S3 boards).
 * Servo channel map (see config.json cameras.*.pan_channel / tilt_channel):
 *   CamBot1: ch0 = pan, ch1 = tilt.  CamBot2: ch2 = pan, ch3 = tilt.
 *
 * Requires the "Adafruit PWM Servo Driver Library".
 */

#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

// ---- Servo driver -------------------------------------------------------
Adafruit_PWMServoDriver pwm = Adafruit_PWMServoDriver(0x40);
const int NUM_CHANNELS = 16;
const int PULSE_MIN_US = 500;    // safety clamp
const int PULSE_MAX_US = 2500;
const unsigned long PWM_PERIOD_US = 20000;  // 50 Hz
const int PWM_STEPS = 4096;                 // 12-bit PCA9685 counter
int currentPulseUs[NUM_CHANNELS];

void setPulseUs(int channel, int us) {
  if (channel < 0 || channel >= NUM_CHANNELS) return;
  us = constrain(us, PULSE_MIN_US, PULSE_MAX_US);
  currentPulseUs[channel] = us;
  int ticks = (long)us * PWM_STEPS / PWM_PERIOD_US;
  pwm.setPWM(channel, 0, ticks);
}

// Parse a line like "S0:1500;1:1500;2:1450;3:1600".
void handleServoCommand(const String &line) {
  int i = 1;                       // skip leading 'S'
  while (i < line.length()) {
    int colon = line.indexOf(':', i);
    if (colon < 0) break;
    int semi = line.indexOf(';', colon);
    if (semi < 0) semi = line.length();
    int ch = line.substring(i, colon).toInt();
    int us = line.substring(colon + 1, semi).toInt();
    setPulseUs(ch, us);
    i = semi + 1;
  }
}

void setup() {
  Serial.begin(115200);
  Wire.begin();                    // default SDA/SCL
  pwm.begin();
  pwm.setPWMFreq(50);              // 50 Hz for hobby servos

  for (int c = 0; c < 4; c++) setPulseUs(c, 1500);   // centre the CamBots
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.startsWith("S")) handleServoCommand(line);
  }
}
