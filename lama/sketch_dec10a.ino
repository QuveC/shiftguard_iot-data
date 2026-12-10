#include "esp_camera.h"
#include "esp_http_server.h"
#include <WiFi.h>

constexpr char AP_SSID[] = "ShiftGuard-CAM";
constexpr char AP_PASS[] = "danis123";

camera_config_t cameraConfig() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = 5;
  c.pin_d1 = 18;
  c.pin_d2 = 19;
  c.pin_d3 = 21;
  c.pin_d4 = 36;
  c.pin_d5 = 39;
  c.pin_d6 = 34;
  c.pin_d7 = 35;
  c.pin_xclk = 0;
  c.pin_pclk = 22;
  c.pin_vsync = 25;
  c.pin_href = 23;
  c.pin_sccb_sda = 26;
  c.pin_sccb_scl = 27;
  c.pin_pwdn = 32;
  c.pin_reset = -1;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_VGA;
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  return c;
}

esp_err_t streamHandler(httpd_req_t* req) {
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  char header[96];
  while (true) {
    camera_fb_t* fb = esp_camera_fb_get();
    if (!fb) return ESP_FAIL;
    size_t n = snprintf(header, sizeof(header),
                        "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n",
                        (unsigned)fb->len);
    esp_err_t res = httpd_resp_send_chunk(req, header, n);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char*)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) return res;
  }
}

void startServer() {
  httpd_config_t config = HTTPD_DEFAULT_CONFIG();
  config.server_port = 81;
  config.ctrl_port = 32769;
  httpd_uri_t stream = {"/stream", HTTP_GET, streamHandler, nullptr};
  httpd_handle_t server = nullptr;
  if (httpd_start(&server, &config) == ESP_OK) httpd_register_uri_handler(server, &stream);
}

void setup() {
  Serial.begin(115200);
  delay(1000);
  Serial.println("BOOT");
  camera_config_t config = cameraConfig();
  if (esp_camera_init(&config) != ESP_OK) {
    Serial.println("CAMERA_FAIL");
    return;
  }
  Serial.println("CAMERA_OK");
  WiFi.persistent(false);
  WiFi.mode(WIFI_AP);
  if (!WiFi.softAP(AP_SSID, AP_PASS)) {
    Serial.println("AP_FAIL");
    return;
  }
  WiFi.setTxPower(WIFI_POWER_8_5dBm);
  startServer();
  Serial.printf("WiFi kamera: %s / %s\n", AP_SSID, AP_PASS);
  Serial.print("Buka: http://");
  Serial.print(WiFi.softAPIP());
  Serial.println(":81/stream");
}

void loop() {
  delay(10000);
}
