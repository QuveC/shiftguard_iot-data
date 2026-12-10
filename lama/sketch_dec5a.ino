#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

constexpr uint8_t DHT_PIN = 4;
constexpr uint8_t LDR_PIN = 34;
constexpr uint8_t BUZZER_PIN = 25;
constexpr uint8_t RELAY1_PIN = 26;
constexpr uint8_t RELAY2_PIN = 27;
constexpr uint8_t GREEN_PIN = 14;
constexpr uint8_t YELLOW_PIN = 12;
constexpr uint8_t RED_PIN = 13;
constexpr unsigned long INTERVAL_MS = 2000;

DHT dht(DHT_PIN, DHT11);
Adafruit_SSD1306 oled(128, 64, &Wire, -1);
unsigned long lastRead = 0;
char currentState = '0';
float temp = NAN;
float hum = NAN;
bool oledReady = false;

uint8_t findOled() {
  for (uint8_t address : {0x3C, 0x3D}) {
    Wire.beginTransmission(address);
    if (Wire.endTransmission() == 0) return address;
  }
  return 0;
}

void showScreen() {
  if (!oledReady) return;
  const char* label = currentState == '2' ? "BAHAYA" : currentState == '1' ? "LELAH" : "SAFE";
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(3);
  oled.setCursor(0, 0);
  oled.print(label);
  oled.setTextSize(1);
  oled.setCursor(0, 36);
  if (isnan(temp) || isnan(hum)) {
    oled.print("DHT error");
  } else {
    oled.printf("Suhu : %.1f C", temp);
    oled.setCursor(0, 50);
    oled.printf("Hum  : %.1f %%", hum);
  }
  oled.display();
}

void setState(char state) {
  currentState = state;
  digitalWrite(GREEN_PIN, state == '0');
  digitalWrite(YELLOW_PIN, state == '1');
  digitalWrite(RED_PIN, state == '2');
  digitalWrite(BUZZER_PIN, state == '2' ? LOW : HIGH);
  digitalWrite(RELAY1_PIN, state == '0' ? HIGH : LOW);
  digitalWrite(RELAY2_PIN, state == '0' ? HIGH : LOW);
  showScreen();
}

void readCommand() {
  if (!Serial.available()) return;
  char command = Serial.read();
  if (command >= '0' && command <= '2') setState(command);
}

void readSensors() {
  temp = dht.readTemperature();
  hum = dht.readHumidity();
  int ldr = analogRead(LDR_PIN);
  showScreen();
  if (isnan(temp) || isnan(hum)) {
    Serial.printf("DHT_FAIL,LDR:%d\n", ldr);
    return;
  }
  Serial.printf("TEMP:%.1f,HUM:%.1f,LDR:%d\n", temp, hum, ldr);
}

void setup() {
  digitalWrite(RELAY1_PIN, HIGH);
  digitalWrite(RELAY2_PIN, HIGH);
  digitalWrite(BUZZER_PIN, HIGH);
  pinMode(RELAY1_PIN, OUTPUT);
  pinMode(RELAY2_PIN, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(GREEN_PIN, OUTPUT);
  pinMode(YELLOW_PIN, OUTPUT);
  pinMode(RED_PIN, OUTPUT);
  Serial.begin(115200);
  dht.begin();
  Wire.begin(21, 22);
  uint8_t address = findOled();
  oledReady = address != 0 && oled.begin(SSD1306_SWITCHCAPVCC, address);
  if (!oledReady) Serial.println("OLED_FAIL");
  setState('0');
}

void loop() {
  readCommand();
  if (millis() - lastRead < INTERVAL_MS) return;
  lastRead = millis();
  readSensors();
}
