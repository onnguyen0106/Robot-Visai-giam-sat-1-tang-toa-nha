#include <WiFi.h>
#include <math.h>

const char* ssid = "ESP32_MFAC_Robot";
const char* password = "12345678";

WiFiServer server(8888);
WiFiClient client;

#define MOTOR_L_PWM 23
#define MOTOR_L_IN4 19
#define MOTOR_L_IN3 18
const int PWM_FREQ = 20000;
const int PWM_CHANNEL_L = 0;
const int PWM_RESOLUTION = 8; // 8-bit: 0..255

#define MOTOR_R_PWM 25
#define MOTOR_R_IN1 26
#define MOTOR_R_IN2 27
const int PWM_CHANNEL_R = 1;
const int PWM_MAX = 255;

#define ENCODER_L_A 32
#define ENCODER_L_B 33
#define ENCODER_R_A 16
#define ENCODER_R_B 17

// Chinh lai theo so xung / vong (sau nhan he so ngat) cua encoder thuc te
const float PULSES_PER_REV = 21.3f * 2.0f * 11.0f;

volatile long encoderCountL = 0;
volatile long encoderCountR = 0;

unsigned long SAMPLE_TIME = 50; // ms (chu ky dieu khien, odometry & telemetry)

unsigned long lastSampleTime = 0;

long previousEncoderCountL = 0;
long previousEncoderCountR = 0;

int targetPwmL = 0;
int targetPwmR = 0;

// ==================== THONG SO ROBOT, PURE PURSUIT & PID ====================
struct RobotParams {
  float r;
  float L;
  float Ts;
  float v_ref;
  float k_max;
  float Ld;
};

RobotParams robotCfg = {0.0325f, 0.075f, 0.050f, 0.70f, 1.00f, 0.10f};

struct WheelPID {
  float kp;
  float ki;
  float kd;
  float k_ff;
  float k_acc;
  float c_ff;

  float integral;
  float prevError;
  float prevOmegaDes;
};

WheelPID pidL = {2.28f, 12.34f, 0.312f, 8.48f, 0.002f, 16.40f, 0.0f, 0.0f, 0.0f};
WheelPID pidR = {1.06f, 25.86f, 0.386f, 6.88f, 0.369f, 14.12f, 0.0f, 0.0f, 0.0f};

// ==================== QUY DAO THAM CHIEU & TRANG THAI ====================
struct TrajPoint {
  float x;
  float y;
  float theta;
};

const int MAX_TRAJ_POINTS = 2000;
TrajPoint trajBuffer[MAX_TRAJ_POINTS];
int trajCount = 0;
int currentTrajIdx = 0;
bool hasActiveTraj = false;
bool isRunning = false;
bool hasInitPose = false;

float estX = 0.0f;
float estY = 0.0f;
float estTheta = 0.0f;

float omegaL_des = 0.0f;
float omegaR_des = 0.0f;
float omegaL_meas = 0.0f;
float omegaR_meas = 0.0f;

String rxBuffer = "";

// ==================== ENCODER ISR & MOTOR DRIVER ====================
void IRAM_ATTR encoderLeftISR() {
  bool a = digitalRead(ENCODER_L_A);
  bool b = digitalRead(ENCODER_L_B);
  if (a == b) encoderCountL++;
  else encoderCountL--;
}

void IRAM_ATTR encoderRightISR() {
  bool a = digitalRead(ENCODER_R_A);
  bool b = digitalRead(ENCODER_R_B);
  if (a == b) encoderCountR--;
  else encoderCountR++;
}

void setMotorLeft(int pwm) {
  pwm = constrain(pwm, -PWM_MAX, PWM_MAX);
  if (pwm > 0) {
    digitalWrite(MOTOR_L_IN3, HIGH);
    digitalWrite(MOTOR_L_IN4, LOW);
    ledcWrite(PWM_CHANNEL_L, pwm);
  } else if (pwm < 0) {
    digitalWrite(MOTOR_L_IN3, LOW);
    digitalWrite(MOTOR_L_IN4, HIGH);
    ledcWrite(PWM_CHANNEL_L, abs(pwm));
  } else {
    digitalWrite(MOTOR_L_IN3, LOW);
    digitalWrite(MOTOR_L_IN4, LOW);
    ledcWrite(PWM_CHANNEL_L, 0);
  }
}

void setMotorRight(int pwm) {
  pwm = constrain(pwm, -PWM_MAX, PWM_MAX);
  if (pwm > 0) {
    digitalWrite(MOTOR_R_IN1, HIGH);
    digitalWrite(MOTOR_R_IN2, LOW);
    ledcWrite(PWM_CHANNEL_R, pwm);
  } else if (pwm < 0) {
    digitalWrite(MOTOR_R_IN1, LOW);
    digitalWrite(MOTOR_R_IN2, HIGH);
    ledcWrite(PWM_CHANNEL_R, abs(pwm));
  } else {
    digitalWrite(MOTOR_R_IN1, LOW);
    digitalWrite(MOTOR_R_IN2, LOW);
    ledcWrite(PWM_CHANNEL_R, 0);
  }
}

void stopMotorsAndResetControllers() {
  isRunning = false;
  targetPwmL = 0;
  targetPwmR = 0;
  omegaL_des = 0.0f;
  omegaR_des = 0.0f;
  pidL.integral = 0.0f;
  pidL.prevError = 0.0f;
  pidL.prevOmegaDes = 0.0f;
  pidR.integral = 0.0f;
  pidR.prevError = 0.0f;
  pidR.prevOmegaDes = 0.0f;
  setMotorLeft(0);
  setMotorRight(0);
}

// ==================== PHAN TICH JSON NHAN TU PYTHON ====================
bool extractFloatField(const String& src, const char* key, float& outVal) {
  String pattern = String("\"") + key + "\":";
  int pos = src.indexOf(pattern);
  if (pos == -1) return false;
  int start = pos + pattern.length();
  while (start < (int)src.length() && (src[start] == ' ' || src[start] == '\t')) {
    start++;
  }
  int end = start;
  while (end < (int)src.length()) {
    char c = src[end];
    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
      end++;
    } else {
      break;
    }
  }
  if (end <= start) return false;
  outVal = src.substring(start, end).toFloat();
  return true;
}

void parseParamsMessage(const String& line) {
  float val;
  if (extractFloatField(line, "r", val)) robotCfg.r = val;
  if (extractFloatField(line, "L", val)) robotCfg.L = val;
  if (extractFloatField(line, "Ts", val) && val > 0.0f) {
    robotCfg.Ts = val;
    SAMPLE_TIME = max(1UL, (unsigned long)roundf(val * 1000.0f));
  }
  if (extractFloatField(line, "v_ref", val)) robotCfg.v_ref = val;
  if (extractFloatField(line, "k_max", val)) robotCfg.k_max = fabsf(val);
  if (extractFloatField(line, "Ld", val) && val > 1e-4f) robotCfg.Ld = val;

  int leftIdx = line.indexOf("\"left\"");
  int rightIdx = line.indexOf("\"right\"");

  if (leftIdx != -1) {
    String subL = (rightIdx != -1 && rightIdx > leftIdx) ? line.substring(leftIdx, rightIdx) : line.substring(leftIdx);
    if (extractFloatField(subL, "kp", val)) pidL.kp = val;
    if (extractFloatField(subL, "ki", val)) pidL.ki = val;
    if (extractFloatField(subL, "kd", val)) pidL.kd = val;
    if (extractFloatField(subL, "k_ff", val)) pidL.k_ff = val;
    if (extractFloatField(subL, "k_acc", val)) pidL.k_acc = val;
    if (extractFloatField(subL, "c_ff", val)) pidL.c_ff = val;
  }

  if (rightIdx != -1) {
    String subR = line.substring(rightIdx);
    if (extractFloatField(subR, "kp", val)) pidR.kp = val;
    if (extractFloatField(subR, "ki", val)) pidR.ki = val;
    if (extractFloatField(subR, "kd", val)) pidR.kd = val;
    if (extractFloatField(subR, "k_ff", val)) pidR.k_ff = val;
    if (extractFloatField(subR, "k_acc", val)) pidR.k_acc = val;
    if (extractFloatField(subR, "c_ff", val)) pidR.c_ff = val;
  }

  stopMotorsAndResetControllers();
  trajCount = 0;
  currentTrajIdx = 0;
  hasActiveTraj = false;
  hasInitPose = false;
}

void parseInitPoseMessage(const String& line) {
  float x = 0.0f, y = 0.0f, theta = 0.0f;
  if (extractFloatField(line, "x", x) && extractFloatField(line, "y", y)) {
    extractFloatField(line, "theta", theta);
    estX = x;
    estY = y;
    estTheta = theta;
    hasInitPose = true;
  }
}

void appendRefPoint(float x, float y, float theta) {
  if (trajCount == 0 && !hasInitPose) {
    estX = x;
    estY = y;
    estTheta = theta;
    hasInitPose = true;
  }
  if (trajCount < MAX_TRAJ_POINTS) {
    trajBuffer[trajCount++] = {x, y, theta};
    hasActiveTraj = true;
  }
}

void parseRefPointMessage(const String& line) {
  float x = 0.0f, y = 0.0f, theta = 0.0f;
  if (extractFloatField(line, "x", x) && extractFloatField(line, "y", y)) {
    extractFloatField(line, "theta", theta);
    appendRefPoint(x, y, theta);
  }
}

void parseTrajBatchMessage(const String& line) {
  int arrPos = line.indexOf("\"points\"");
  if (arrPos == -1) return;
  int idx = arrPos;
  while (idx < (int)line.length()) {
    int objStart = line.indexOf('{', idx);
    if (objStart == -1) break;
    int objEnd = line.indexOf('}', objStart);
    if (objEnd == -1) break;
    String item = line.substring(objStart, objEnd + 1);
    float x = 0.0f, y = 0.0f, theta = 0.0f;
    if (extractFloatField(item, "x", x) && extractFloatField(item, "y", y)) {
      extractFloatField(item, "theta", theta);
      appendRefPoint(x, y, theta);
    }
    idx = objEnd + 1;
  }
}

void processCommand(String command) {
  command.trim();
  if (command.length() == 0) return;

  if (command.indexOf("\"type\":\"params\"") != -1 || command.indexOf("\"type\": \"params\"") != -1) {
    parseParamsMessage(command);
  } else if (command.indexOf("\"type\":\"init_pose\"") != -1 || command.indexOf("\"type\": \"init_pose\"") != -1) {
    parseInitPoseMessage(command);
  } else if (command.indexOf("\"type\":\"ref_point\"") != -1 || command.indexOf("\"type\": \"ref_point\"") != -1) {
    parseRefPointMessage(command);
  } else if (command.indexOf("\"type\":\"traj_batch\"") != -1 || command.indexOf("\"type\": \"traj_batch\"") != -1) {
    parseTrajBatchMessage(command);
  } else if (command.indexOf("\"type\":\"start\"") != -1 || command.indexOf("\"type\": \"start\"") != -1 || command.indexOf("\"type\":\"traj_end\"") != -1 || command.indexOf("\"type\": \"traj_end\"") != -1) {
    if (hasActiveTraj && trajCount > 0) {
      currentTrajIdx = 0;
      isRunning = true;
    }
  } else if (command.indexOf("\"type\":\"stop\"") != -1 || command.indexOf("\"type\": \"stop\"") != -1 || command == "STOP") {
    stopMotorsAndResetControllers();
    hasActiveTraj = false;
  }
}

void receiveCommand() {
  if (!client || !client.connected()) return;
  while (client.available()) {
    char c = client.read();
    if (c == '\n') {
      processCommand(rxBuffer);
      rxBuffer = "";
    } else if (c != '\r') {
      rxBuffer += c;
      if (rxBuffer.length() > 16384) {
        rxBuffer = "";
      }
    }
  }
}

// ==================== PURE PURSUIT THUAN TUY DEN KHI CACH DICH < 10CM ====================
void computePurePursuitAndWheelSpeeds(float& outOmegaL, float& outOmegaR) {
  if (!isRunning || !hasActiveTraj || trajCount <= 0) {
    outOmegaL = 0.0f;
    outOmegaR = 0.0f;
    return;
  }

  // Dung khi khoang cach toi diem cuoi < 0.10 m (10 cm)
  float endDx = trajBuffer[trajCount - 1].x - estX;
  float endDy = trajBuffer[trajCount - 1].y - estY;
  float distToEnd = hypotf(endDx, endDy);
  if (distToEnd < 0.10f) {
    stopMotorsAndResetControllers();
    hasActiveTraj = false;
    return;
  }

  float bestDistSq = 1e12f;
  int bestIdx = currentTrajIdx;
  int searchStart = max(0, currentTrajIdx - 10);
  for (int i = searchStart; i < trajCount; i++) {
    float dx = trajBuffer[i].x - estX;
    float dy = trajBuffer[i].y - estY;
    float d2 = dx * dx + dy * dy;
    if (d2 < bestDistSq) {
      bestDistSq = d2;
      bestIdx = i;
    }
  }
  currentTrajIdx = bestIdx;

  float targetX = trajBuffer[trajCount - 1].x;
  float targetY = trajBuffer[trajCount - 1].y;
  bool foundLookahead = false;
  for (int j = currentTrajIdx; j < trajCount; j++) {
    float dist = hypotf(trajBuffer[j].x - estX, trajBuffer[j].y - estY);
    if (dist >= robotCfg.Ld) {
      targetX = trajBuffer[j].x;
      targetY = trajBuffer[j].y;
      foundLookahead = true;
      break;
    }
  }
  if (!foundLookahead) {
    targetX = trajBuffer[trajCount - 1].x;
    targetY = trajBuffer[trajCount - 1].y;
  }

  float dxGlobal = targetX - estX;
  float dyGlobal = targetY - estY;
  float cosT = cosf(-estTheta);
  float sinT = sinf(-estTheta);
  float yLocal = sinT * dxGlobal + cosT * dyGlobal;
  float ldEff = max(hypotf(dxGlobal, dyGlobal), 1e-4f);

  float kappa = (2.0f * yLocal) / (ldEff * ldEff);
  if (robotCfg.k_max > 1e-6f) {
    kappa = constrain(kappa, -robotCfg.k_max, robotCfg.k_max);
  }

  // Pure Pursuit thuan tuy: giu nguyen v_des = robotCfg.v_ref, khong tu giam toc
  float v_des = robotCfg.v_ref;
  float omega_des = v_des * kappa;

  float vL_des = v_des - omega_des * robotCfg.L;
  float vR_des = v_des + omega_des * robotCfg.L;

  float r_safe = max(robotCfg.r, 1e-5f);
  outOmegaL = vL_des / r_safe;
  outOmegaR = vR_des / r_safe;
}

int computeWheelPwmPID(float omegaDes, float omegaMeas, WheelPID& pid, float dt) {
  if (!isRunning || (fabsf(omegaDes) < 1e-4f && fabsf(omegaMeas) < 1e-3f)) {
    pid.integral = 0.0f;
    pid.prevError = 0.0f;
    pid.prevOmegaDes = 0.0f;
    return 0;
  }

  float err = omegaDes - omegaMeas;
  pid.integral += err * dt;
  pid.integral = constrain(pid.integral, -120.0f, 120.0f);

  float deriv = (err - pid.prevError) / max(dt, 1e-4f);
  float dOmegaDesDt = (omegaDes - pid.prevOmegaDes) / max(dt, 1e-4f);

  float u_ff = pid.k_ff * omegaDes + pid.k_acc * dOmegaDesDt;
  if (fabsf(omegaDes) > 1e-4f) {
    u_ff += (omegaDes > 0.0f ? pid.c_ff : -pid.c_ff);
  }

  float u_pid = pid.kp * err + pid.ki * pid.integral + pid.kd * deriv;
  float pwmFloat = u_ff + u_pid;

  pid.prevError = err;
  pid.prevOmegaDes = omegaDes;

  return (int)roundf(constrain(pwmFloat, -(float)PWM_MAX, (float)PWM_MAX));
}

void updateControlAndTelemetry() {
  unsigned long now = millis();
  if (now - lastSampleTime < SAMPLE_TIME) return;
  unsigned long elapsedMs = now - lastSampleTime;
  lastSampleTime = now;

  float dt = (elapsedMs > 0) ? (elapsedMs / 1000.0f) : robotCfg.Ts;

  long countL, countR;
  noInterrupts();
  countL = encoderCountL;
  countR = encoderCountR;
  interrupts();

  long deltaL = -(countL - previousEncoderCountL);
  long deltaR = -(countR - previousEncoderCountR);
  previousEncoderCountL = countL;
  previousEncoderCountR = countR;

  omegaL_meas = (2.0f * (float)PI * (float)deltaL) / (PULSES_PER_REV * dt);
  omegaR_meas = (2.0f * (float)PI * (float)deltaR) / (PULSES_PER_REV * dt);

  if (isRunning) {
    computePurePursuitAndWheelSpeeds(omegaL_des, omegaR_des);
    targetPwmL = computeWheelPwmPID(omegaL_des, omegaL_meas, pidL, dt);
    targetPwmR = computeWheelPwmPID(omegaR_des, omegaR_meas, pidR, dt);
    setMotorLeft(targetPwmL);
    setMotorRight(targetPwmR);

    float v_m = robotCfg.r * (omegaR_meas + omegaL_meas) * 0.5f;
    float w_m = robotCfg.r * (omegaR_meas - omegaL_meas) / max(2.0f * robotCfg.L, 1e-5f);
    float thMid = estTheta + 0.5f * w_m * dt;
    estX += v_m * dt * cosf(thMid);
    estY += v_m * dt * sinf(thMid);
    estTheta += w_m * dt;
  } else {
    setMotorLeft(0);
    setMotorRight(0);
  }

  if (client && client.connected()) {
    client.printf("{\"omega_L\":%.4f,\"omega_R\":%.4f}\n", omegaL_meas, omegaR_meas);
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(MOTOR_L_IN3, OUTPUT);
  pinMode(MOTOR_L_IN4, OUTPUT);
  pinMode(MOTOR_R_IN1, OUTPUT);
  pinMode(MOTOR_R_IN2, OUTPUT);

  pinMode(ENCODER_L_A, INPUT_PULLUP);
  pinMode(ENCODER_L_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENCODER_L_A), encoderLeftISR, CHANGE);

  pinMode(ENCODER_R_A, INPUT_PULLUP);
  pinMode(ENCODER_R_B, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(ENCODER_R_A), encoderRightISR, CHANGE);

  ledcSetup(PWM_CHANNEL_L, PWM_FREQ, PWM_RESOLUTION);
  ledcAttachPin(MOTOR_L_PWM, PWM_CHANNEL_L);

  ledcSetup(PWM_CHANNEL_R, PWM_FREQ, PWM_RESOLUTION);
  ledcAttachPin(MOTOR_R_PWM, PWM_CHANNEL_R);

  stopMotorsAndResetControllers();

  WiFi.softAP(ssid, password);
  server.begin();
  lastSampleTime = millis();
}

void loop() {
  if (!client || !client.connected()) {
    WiFiClient newClient = server.available();
    if (newClient) {
      client = newClient;
      client.setTimeout(5);
      rxBuffer = "";
      stopMotorsAndResetControllers();
      hasActiveTraj = false;
      Serial.println("Python GUI connected!");
    }
  }

  receiveCommand();
  updateControlAndTelemetry();
}