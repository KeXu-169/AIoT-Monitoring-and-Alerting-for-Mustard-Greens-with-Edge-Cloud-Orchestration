

#include <Wire.h>
#include <SPI.h>
#include <LoRa.h>
#include <BH1750.h>
#include <Adafruit_SHT31.h>
#include <ModbusMaster.h>
#include <ThreeWire.h>
#include <RtcDS1302.h>
#include <driver/gpio.h>
#include <esp_sleep.h>

// ---------------- Chan (theo so do mach) ----------------
#define DS1302_CLK 13
#define DS1302_DAT 12
#define DS1302_RST 14

#define SHT_SDA 26
#define SHT_SCL 27
#define SHT_VCC 25

#define BH_SDA 21
#define BH_SCL 22
#define BH_VCC 2

#define SOIL_RX 16
#define SOIL_TX 17
#define RELAY_SOIL 4
#define RELAY_ON HIGH                  // doi thanh LOW neu jumper relay de muc thap
#define RELAY_OFF (RELAY_ON == HIGH ? LOW : HIGH)

#define LORA_SCK 18
#define LORA_MISO 19
#define LORA_MOSI 23
#define LORA_NSS 5
#define LORA_RST 33
#define LORA_DIO0 34

#define BAT_PIN 35

// ---------------- Cau hinh chung ----------------
#define NODE_ID 1
#define SLEEP_SECONDS 30
#define TIME_CMD_WAIT_MS 8000          // thoi gian doi lenh SET/AUTO sau khi reset

#define R_TOP 100000.0f                // dien tro phia pin
#define R_BOT 27000.0f                 // dien tro xuong mat

#define SOIL_ID 1
#define SOIL_BAUD 4800
#define SOIL_WARMUP_MS 3000
#define SENSOR_WARMUP_MS 200

// LoRa: hai dau phai trung nhau
#define LORA_FREQ 433E6
#define LORA_SF 7
#define LORA_BW 125E3
#define LORA_CR 5                      // 4/5
#define LORA_SYNC 0x12
#define LORA_TX_DBM 17

// ---------------- Goi LoRa binary 28 byte (little-endian) ----------------
#define ST_BAT  (1 << 0)
#define ST_RTC  (1 << 1)
#define ST_SHT  (1 << 2)
#define ST_BH   (1 << 3)
#define ST_SOIL (1 << 4)

// Gia tri MAC DINH khi cam bien khong do duoc (Pi nhan ra la LOI)
#define NA_U16 0xFFFF                  // 65535
#define NA_S16 (-32768)
#define NA_U32 0xFFFFFFFFUL

struct __attribute__((packed)) Packet {
  uint8_t  node_id;
  uint8_t  status;      // bit = 1: cam bien do duoc
  uint32_t epoch;       // giay tu 1970 (tinh tu gio RTC, khong doi mui gio)
  uint16_t battery;     // V x100
  uint16_t lux;         // x1
  int16_t  air_temp;    // C x100
  uint16_t air_hum;     // % x100
  int16_t  soil_temp;   // C x10
  uint16_t soil_hum;    // % x10
  uint16_t ph;          // x100
  uint16_t n, p, k;     // mg/kg
  uint16_t ec;          // uS/cm
};

// ---------------- Thiet bi ----------------
ThreeWire rtcWire(DS1302_DAT, DS1302_CLK, DS1302_RST);
RtcDS1302<ThreeWire> rtc(rtcWire);
Adafruit_SHT31 sht;
TwoWire I2C_AUX = TwoWire(1);
BH1750 lightMeter(0x23);
ModbusMaster soil;

// ---------------- Ket qua do (NAN = khong do duoc) ----------------
float vbat = NAN, airT = NAN, airH = NAN, lux = NAN;
float soilH = NAN, soilT = NAN, soilEC = NAN, soilPH = NAN;
float soilN = NAN, soilP = NAN, soilK = NAN;
bool rtcOK = false;
uint32_t epoch = 0;
char timeStr[20] = "LOI";

// ======================================================
// Ham dung chung
// ======================================================

// Loc nhieu: trung vi cua n mau (sap xep tai cho)
float median(float *a, int n)
{
  for (int i = 1; i < n; i++) {
    float key = a[i];
    int j = i - 1;
    while (j >= 0 && a[j] > key) {
      a[j + 1] = a[j];
      j--;
    }
    a[j + 1] = key;
  }
  if (n % 2) return a[n / 2];
  return (a[n / 2 - 1] + a[n / 2]) / 2.0f;
}

// Kiem tra dai hop le, ngoai dai -> NAN (coi la loi). Khong cong/nhan sai so.
float checkRange(float v, float lo, float hi)
{
  if (isnan(v)) return NAN;
  if (v < lo || v > hi) return NAN;
  return v;
}

uint16_t toU16(float v, float scale)
{
  if (isnan(v)) return NA_U16;
  long x = lroundf(v * scale);
  if (x < 0) x = 0;
  if (x > 65534) x = 65534;        // 65535 danh rieng cho "loi"
  return (uint16_t)x;
}

int16_t toS16(float v, float scale)
{
  if (isnan(v)) return NA_S16;
  long x = lroundf(v * scale);
  if (x < -32767) x = -32767;      // -32768 danh rieng cho "loi"
  if (x > 32767) x = 32767;
  return (int16_t)x;
}

// Giu muc LOW cho chan nguon/relay trong luc deep sleep
void holdPins(bool enable)
{
  gpio_num_t pins[3] = {(gpio_num_t)RELAY_SOIL, (gpio_num_t)SHT_VCC, (gpio_num_t)BH_VCC};
  for (int i = 0; i < 3; i++) {
    if (enable) gpio_hold_en(pins[i]);
    else gpio_hold_dis(pins[i]);
  }
  if (enable) gpio_deep_sleep_hold_en();
  else gpio_deep_sleep_hold_dis();
}

// ======================================================
// Doc cam bien
// ======================================================

// Pin: trung vi 10 mau
void readBattery()
{
  float s[10];
  for (int i = 0; i < 10; i++) {
    s[i] = analogReadMilliVolts(BAT_PIN);
    delay(10);
  }
  vbat = median(s, 10) / 1000.0f * (R_TOP + R_BOT) / R_BOT;
}

// RTC DS1302 (chi doc)
void readRTC()
{
  rtc.Begin();
  RtcDateTime t = rtc.GetDateTime();
  rtcOK = rtc.GetIsRunning() && t.Year() >= 2024 && t.Year() <= 2099;
  if (rtcOK) {
    epoch = t.Unix32Time();
    snprintf(timeStr, sizeof(timeStr), "%04u-%02u-%02u %02u:%02u:%02u",
             t.Year(), t.Month(), t.Day(), t.Hour(), t.Minute(), t.Second());
  }
}

// SHT30: trung vi 5 mau
void readSHT30()
{
  digitalWrite(SHT_VCC, HIGH);
  delay(SENSOR_WARMUP_MS);
  Wire.begin(SHT_SDA, SHT_SCL);

  if (sht.begin(0x44)) {
    float t[5], h[5];
    int n = 0;
    for (int i = 0; i < 5; i++) {
      float tt = sht.readTemperature();
      float hh = sht.readHumidity();
      if (!isnan(tt) && !isnan(hh)) {
        t[n] = tt;
        h[n] = hh;
        n++;
      }
      delay(100);
    }
    if (n > 0) {
      airT = median(t, n);
      airH = median(h, n);
    }
  }

  Wire.end();
  digitalWrite(SHT_VCC, LOW);
}

// BH1750: trung vi 5 mau
void readBH1750()
{
  digitalWrite(BH_VCC, HIGH);
  delay(SENSOR_WARMUP_MS);
  I2C_AUX.begin(BH_SDA, BH_SCL);

  if (lightMeter.begin(BH1750::CONTINUOUS_HIGH_RES_MODE, 0x23, &I2C_AUX)) {
    delay(200);
    float s[5];
    int n = 0;
    for (int i = 0; i < 5; i++) {
      float v = lightMeter.readLightLevel();
      if (v >= 0) {
        s[n] = v;
        n++;
      }
      delay(150);
    }
    if (n > 0) lux = median(s, n);
  }

  I2C_AUX.end();
  digitalWrite(BH_VCC, LOW);
}

// Trung vi cua mot thanh ghi Modbus qua n lan doc
float medianReg(uint16_t r[][7], int n, int idx, bool isSigned)
{
  float f[3];
  for (int i = 0; i < n; i++) {
    if (isSigned) f[i] = (float)(int16_t)r[i][idx];
    else f[i] = (float)r[i][idx];
  }
  return median(f, n);
}

// Dat 7-in-1 (RS485 Modbus): doc 3 lan, trung vi tung thanh ghi
void readSoil()
{
  digitalWrite(RELAY_SOIL, RELAY_ON);
  delay(SOIL_WARMUP_MS);
  Serial2.begin(SOIL_BAUD, SERIAL_8N1, SOIL_RX, SOIL_TX);
  soil.begin(SOIL_ID, Serial2);
  delay(500);

  uint16_t r[3][7];
  int n = 0;
  for (int i = 0; i < 3; i++) {
    if (soil.readHoldingRegisters(0x0000, 7) == ModbusMaster::ku8MBSuccess) {
      for (int j = 0; j < 7; j++) r[n][j] = soil.getResponseBuffer(j);
      n++;
    }
    delay(300);
  }

  Serial2.end();
  digitalWrite(RELAY_SOIL, RELAY_OFF);

  if (n == 0) return;

  soilH  = medianReg(r, n, 0, false) / 10.0f;
  soilT  = medianReg(r, n, 1, true) / 10.0f;
  soilEC = medianReg(r, n, 2, false);
  soilPH = medianReg(r, n, 3, false) / 10.0f;
  soilN  = medianReg(r, n, 4, false);
  soilP  = medianReg(r, n, 5, false);
  soilK  = medianReg(r, n, 6, false);
}

// Kiem tra dai hop le cho tat ca gia tri (ngoai dai -> loi), giu nguyen gia tri do
void applyRangeCheck()
{
  vbat   = checkRange(vbat,   1.0f,  20.0f);
  airT   = checkRange(airT,   -40.0f, 85.0f);
  airH   = checkRange(airH,   0.0f,  100.0f);
  lux    = checkRange(lux,    0.0f,  65000.0f);
  soilH  = checkRange(soilH,  0.0f,  100.0f);
  soilT  = checkRange(soilT,  -40.0f, 80.0f);
  soilEC = checkRange(soilEC, 0.0f,  20000.0f);
  soilPH = checkRange(soilPH, 0.0f,  14.0f);
  soilN  = checkRange(soilN,  0.0f,  65000.0f);
  soilP  = checkRange(soilP,  0.0f,  65000.0f);
  soilK  = checkRange(soilK,  0.0f,  65000.0f);
}

// ======================================================
// Dong goi + gui LoRa
// ======================================================

Packet buildPacket()
{
  Packet p;
  p.node_id   = NODE_ID;
  p.epoch     = rtcOK ? epoch : NA_U32;
  p.battery   = toU16(vbat, 100);
  p.lux       = toU16(lux, 1);
  p.air_temp  = toS16(airT, 100);
  p.air_hum   = toU16(airH, 100);
  p.soil_temp = toS16(soilT, 10);
  p.soil_hum  = toU16(soilH, 10);
  p.ph        = toU16(soilPH, 100);
  p.n         = toU16(soilN, 1);
  p.p         = toU16(soilP, 1);
  p.k         = toU16(soilK, 1);
  p.ec        = toU16(soilEC, 1);

  p.status = 0;
  if (!isnan(vbat)) p.status |= ST_BAT;
  if (rtcOK) p.status |= ST_RTC;
  if (!isnan(airT) && !isnan(airH)) p.status |= ST_SHT;
  if (!isnan(lux)) p.status |= ST_BH;
  if (!isnan(soilH) || !isnan(soilT) || !isnan(soilPH) || !isnan(soilEC)) p.status |= ST_SOIL;
  return p;
}

bool sendLoRa(const Packet &pkt)
{
  SPI.begin(LORA_SCK, LORA_MISO, LORA_MOSI, LORA_NSS);
  LoRa.setPins(LORA_NSS, LORA_RST, LORA_DIO0);

  bool started = false;
  for (int i = 0; i < 3 && !started; i++) {
    started = LoRa.begin(LORA_FREQ);
    if (!started) delay(300);
  }
  if (!started) return false;

  LoRa.setSpreadingFactor(LORA_SF);
  LoRa.setSignalBandwidth(LORA_BW);
  LoRa.setCodingRate4(LORA_CR);
  LoRa.setPreambleLength(8);
  LoRa.setSyncWord(LORA_SYNC);
  LoRa.enableCrc();
  LoRa.setTxPower(LORA_TX_DBM);

  LoRa.beginPacket();
  LoRa.write((const uint8_t *)&pkt, sizeof(pkt));
  bool sent = (LoRa.endPacket() == 1);

  LoRa.sleep();
  LoRa.end();
  return sent;
}

// ======================================================
// In ket qua cuoi cung (duy nhat)
// ======================================================

void printValue(const char *name, float v, int decimals, const char *unit)
{
  if (isnan(v)) Serial.printf("  %-16s: LOI\n", name);
  else Serial.printf("  %-16s: %.*f %s\n", name, decimals, v, unit);
}

void printResult(bool sent, bool coldBoot)
{
  Serial.println();
  Serial.println("============ KET QUA THU THAP ============");
  Serial.printf("  %-16s: %s\n", "Thoi gian", timeStr);
  printValue("Dien ap pin", vbat, 2, "V");
  printValue("Anh sang", lux, 1, "lux");
  printValue("Nhiet do KK", airT, 2, "C");
  printValue("Do am KK", airH, 2, "%");
  printValue("Nhiet do dat", soilT, 1, "C");
  printValue("Do am dat", soilH, 1, "%");
  printValue("pH", soilPH, 2, "");
  printValue("N", soilN, 0, "mg/kg");
  printValue("P", soilP, 0, "mg/kg");
  printValue("K", soilK, 0, "mg/kg");
  printValue("EC", soilEC, 0, "uS/cm");
  Serial.println("------------------------------------------");
  if (sent) Serial.println("  LORA: DA GUI (radio phat xong, khong xac nhan Pi da nhan)");
  else Serial.println("  LORA: KHONG GUI DUOC");
  if (coldBoot) {
    Serial.println("  Sai gio? Trong 8 giay go: SET YYYY-MM-DD HH:MM:SS  hoac  AUTO");
  }
  Serial.println("==========================================");
}

// ======================================================
// Cai gio RTC bang lenh serial (SET / AUTO)
// ======================================================

void setRtcTime(const RtcDateTime &t)
{
  rtc.SetIsWriteProtected(false);
  rtc.SetDateTime(t);
  rtc.SetIsRunning(true);

  RtcDateTime n = rtc.GetDateTime();
  Serial.printf("  Da cai gio RTC: %04u-%02u-%02u %02u:%02u:%02u\n",
                n.Year(), n.Month(), n.Day(), n.Hour(), n.Minute(), n.Second());
}

void handleTimeCommand(String s)
{
  s.trim();
  s.toUpperCase();
  if (s.length() == 0) return;

  if (s == "AUTO") {
    setRtcTime(RtcDateTime(__DATE__, __TIME__));
    return;
  }

  int y, mo, d, h, mi, se;
  if (sscanf(s.c_str(), "SET %d-%d-%d %d:%d:%d", &y, &mo, &d, &h, &mi, &se) == 6 &&
      y >= 2024 && y <= 2099 && mo >= 1 && mo <= 12 && d >= 1 && d <= 31 &&
      h >= 0 && h <= 23 && mi >= 0 && mi <= 59 && se >= 0 && se <= 59) {
    setRtcTime(RtcDateTime(y, mo, d, h, mi, se));
    return;
  }
  Serial.println("  Lenh sai. Dung: SET 2026-11-07 14:30:05  hoac  AUTO");
}

void waitTimeCommand(unsigned long waitMs)
{
  unsigned long start = millis();
  while (millis() - start < waitMs) {
    if (Serial.available()) {
      handleTimeCommand(Serial.readStringUntil('\n'));
      return;
    }
    delay(10);
  }
}

// ======================================================
// SETUP: chay mot luot roi deep sleep
// ======================================================

void setup()
{
  Serial.begin(115200);
  delay(100);

  // Reset/cap nguon/nap code = coldBoot (cho phep chinh gio); tu deep sleep day = khong
  bool coldBoot = (esp_sleep_get_wakeup_cause() != ESP_SLEEP_WAKEUP_TIMER);

  holdPins(false);
  pinMode(RELAY_SOIL, OUTPUT);
  pinMode(SHT_VCC, OUTPUT);
  pinMode(BH_VCC, OUTPUT);
  digitalWrite(RELAY_SOIL, RELAY_OFF);
  digitalWrite(SHT_VCC, LOW);
  digitalWrite(BH_VCC, LOW);

  analogReadResolution(12);
  analogSetPinAttenuation(BAT_PIN, ADC_11db);

  readBattery();
  readRTC();
  readSHT30();
  readBH1750();
  readSoil();
  applyRangeCheck();

  Packet pkt = buildPacket();
  bool sent = sendLoRa(pkt);

  printResult(sent, coldBoot);
  if (coldBoot) waitTimeCommand(TIME_CMD_WAIT_MS);

  Serial.flush();
  digitalWrite(RELAY_SOIL, RELAY_OFF);
  digitalWrite(SHT_VCC, LOW);
  digitalWrite(BH_VCC, LOW);
  holdPins(true);

  esp_sleep_enable_timer_wakeup((uint64_t)SLEEP_SECONDS * 1000000ULL);
  esp_deep_sleep_start();
}

void loop()
{
  // Khong dung: ESP32 chay theo chu ky deep sleep.
}void setup() {
  // put your setup code here, to run once:

}

void loop() {
  // put your main code here, to run repeatedly:

}
