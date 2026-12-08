// esp32_dqn.ino - Chay DQN-CAECO tren ESP32-S3, nhan trang thai qua Serial, tra hanh dong
// Vao : "<id>,s1,s2,s3,s4,s5,s6,s7\n"   (id la so thu tu buoc, 7 so la trang thai)
// Ra  : "<id>,<hanh dong>,<thoi gian suy luan us>"
#include "dqn_weights.h"
static float h1[128], h2[128];
int dqn_act(const float *x, float *q) {
  for (int i = 0; i < 128; i++) { float s = DQN_B1[i]; for (int j = 0; j < 7; j++) s += DQN_W1[i*7+j]*x[j]; h1[i] = s > 0 ? s : 0; }
  for (int i = 0; i < 128; i++) { float s = DQN_B2[i]; for (int j = 0; j < 128; j++) s += DQN_W2[i*128+j]*h1[j]; h2[i] = s > 0 ? s : 0; }
  int best = 0;
  for (int i = 0; i < 4; i++) { float s = DQN_B3[i]; for (int j = 0; j < 128; j++) s += DQN_W3[i*128+j]*h2[j]; q[i] = s; if (s > q[best]) best = i; }
  return best;
}
void setup() { Serial.begin(115200); Serial.setTimeout(2000); }
void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n'); line.trim(); if (!line.length()) return;
  float v[8], q[4]; int k = 0, start = 0;
  for (int i = 0; i <= (int)line.length() && k < 8; i++)
    if (i == (int)line.length() || line[i] == ',') { v[k++] = line.substring(start, i).toFloat(); start = i + 1; }
  if (k != 8) { Serial.println("ERR"); return; }
  long id = (long)v[0];
  int64_t t0 = esp_timer_get_time(); int a = dqn_act(v + 1, q); int64_t dt = esp_timer_get_time() - t0;
  Serial.printf("%ld,%d,%lld\n", id, a, dt);
}
