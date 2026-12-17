// HiveCam: Seeed XIAO ESP32S3 Sense camera streamer for the HiveFly robot dogs.
//
// Board: esp32:esp32:XIAO_ESP32S3:PSRAM=opi  (OPI PSRAM MUST be enabled)
//
// WiFi: joins WIFI_SSID (from wifi_config.h) for 10 s; if that fails or no SSID is set,
//       starts its own access point "HiveCam-<HIVECAM_ID>" (password AP_PASSWORD), IP 192.168.4.1.
// HTTP (port 80): /            tiny HTML page
//                 /capture     single JPEG
//                 /status      JSON {id, ip, mode, ssid, rssi, fps, sensor, ...}
//                 /stream      302 redirect to port 81 (so streaming never blocks port 80)
// HTTP (port 81): /stream      multipart MJPEG
// Serial (USB CDC, 115200): prints "HIVECAM id=A ip=... " every 3 s in text mode.
//   Commands (newline terminated): "MODE SERIAL" -> binary frame mode, "MODE TEXT" -> back,
//   "STATUS" -> print status line, "FPS <n>" -> serial frame rate (1..10).
//   Binary frame: "HCAM" + uint32 little-endian length + JPEG bytes. Text is suppressed
//   while in binary mode. Build with -DHIVECAM_SERIAL_MODE=1 to start in binary mode.

#include <Arduino.h>
#include <WiFi.h>
#include <ESPmDNS.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "esp_timer.h"

#if __has_include("wifi_config.h")
#include "wifi_config.h"
#define HIVECAM_HAVE_CONFIG 1
#else
#include "wifi_config.example.h"
#define HIVECAM_HAVE_CONFIG 0
#endif

#ifndef HIVECAM_ID
#define HIVECAM_ID "A"
#endif
#ifndef HIVECAM_SERIAL_MODE
#define HIVECAM_SERIAL_MODE 0
#endif
#ifndef HIVECAM_FRAME_SIZE
#define HIVECAM_FRAME_SIZE FRAMESIZE_QVGA  // 320x240
#endif
#ifndef HIVECAM_JPEG_QUALITY
#define HIVECAM_JPEG_QUALITY 12  // 0..63, lower = better
#endif
#ifndef HIVECAM_SERIAL_FPS
#define HIVECAM_SERIAL_FPS 5
#endif
#ifndef AP_PASSWORD
#define AP_PASSWORD "hivecam123"
#endif

// ---- XIAO ESP32S3 Sense camera pins (CAMERA_MODEL_XIAO_ESP32S3, matches Seeed wiki) ----
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  10
#define SIOD_GPIO_NUM  40
#define SIOC_GPIO_NUM  39
#define Y9_GPIO_NUM    48
#define Y8_GPIO_NUM    11
#define Y7_GPIO_NUM    12
#define Y6_GPIO_NUM    14
#define Y5_GPIO_NUM    16
#define Y4_GPIO_NUM    18
#define Y3_GPIO_NUM    17
#define Y2_GPIO_NUM    15
#define VSYNC_GPIO_NUM 38
#define HREF_GPIO_NUM  47
#define PCLK_GPIO_NUM  13
#define LED_GPIO_NUM   21  // user LED, active low

#define PART_BOUNDARY "hivecamframe"
static const char *STREAM_CONTENT_TYPE = "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;
static const char *STREAM_BOUNDARY = "\r\n--" PART_BOUNDARY "\r\n";
static const char *STREAM_PART = "Content-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n";

static httpd_handle_t g_http = NULL;
static httpd_handle_t g_stream_http = NULL;
static bool g_cam_ok = false;
static bool g_ap_mode = false;
static volatile bool g_serial_frames = HIVECAM_SERIAL_MODE;
static int g_serial_fps = HIVECAM_SERIAL_FPS;
static const char *g_sensor = "none";
static String g_ip = "0.0.0.0";

// FPS accounting (frames sent on any channel, per second)
static volatile uint32_t g_frame_counter = 0;
static float g_fps = 0.0f;
static volatile int g_stream_clients = 0;

static void count_frame() { g_frame_counter++; }

// ------------------------------------------------------------------ camera
static bool camera_init() {
  camera_config_t c = {};
  c.ledc_channel = LEDC_CHANNEL_0;
  c.ledc_timer = LEDC_TIMER_0;
  c.pin_d0 = Y2_GPIO_NUM;
  c.pin_d1 = Y3_GPIO_NUM;
  c.pin_d2 = Y4_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM;
  c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d5 = Y7_GPIO_NUM;
  c.pin_d6 = Y8_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM;
  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_pclk = PCLK_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM;
  c.pin_href = HREF_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM;
  c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_pwdn = PWDN_GPIO_NUM;
  c.pin_reset = RESET_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = HIVECAM_FRAME_SIZE;
  c.jpeg_quality = HIVECAM_JPEG_QUALITY;
  if (psramFound()) {
    c.fb_location = CAMERA_FB_IN_PSRAM;
    c.fb_count = 2;
    c.grab_mode = CAMERA_GRAB_LATEST;
  } else {
    Serial.println("WARN: no PSRAM found - build with PSRAM=opi. Using DRAM, 1 buffer.");
    c.fb_location = CAMERA_FB_IN_DRAM;
    c.fb_count = 1;
    c.grab_mode = CAMERA_GRAB_WHEN_EMPTY;
  }
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK) {
    Serial.printf("ERROR: camera init failed 0x%x (check ribbon cable / Sense board seating)\n", err);
    return false;
  }
  sensor_t *s = esp_camera_sensor_get();
  if (s) {
    switch (s->id.PID) {
      case OV2640_PID: g_sensor = "OV2640"; break;
      case OV3660_PID: g_sensor = "OV3660"; break;
      case OV5640_PID: g_sensor = "OV5640"; break;
      default: g_sensor = "unknown"; break;
    }
    if (s->id.PID == OV3660_PID || s->id.PID == OV5640_PID) {
      s->set_vflip(s, 1);  // these modules mount inverted relative to OV2640
    }
    s->set_framesize(s, HIVECAM_FRAME_SIZE);
  }
  return true;
}

// ------------------------------------------------------------------ http handlers
static esp_err_t capture_handler(httpd_req_t *req) {
  if (!g_cam_ok) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "camera not initialised");
    return ESP_FAIL;
  }
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "capture failed");
    return ESP_FAIL;
  }
  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Content-Disposition", "inline; filename=capture.jpg");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  esp_err_t res = httpd_resp_send(req, (const char *)fb->buf, fb->len);
  esp_camera_fb_return(fb);
  count_frame();
  return res;
}

static esp_err_t stream_handler(httpd_req_t *req) {
  if (!g_cam_ok) {
    httpd_resp_send_err(req, HTTPD_500_INTERNAL_SERVER_ERROR, "camera not initialised");
    return ESP_FAIL;
  }
  char part[96];
  esp_err_t res = httpd_resp_set_type(req, STREAM_CONTENT_TYPE);
  if (res != ESP_OK) return res;
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");
  g_stream_clients++;
  while (true) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (!fb) {
      res = ESP_FAIL;
      break;
    }
    size_t hlen = snprintf(part, sizeof(part), STREAM_PART, (unsigned)fb->len);
    res = httpd_resp_send_chunk(req, STREAM_BOUNDARY, strlen(STREAM_BOUNDARY));
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, part, hlen);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) break;
    count_frame();
  }
  g_stream_clients--;
  return res;
}

static esp_err_t stream_redirect_handler(httpd_req_t *req) {
  static char loc[64];
  snprintf(loc, sizeof(loc), "http://%s:81/stream", g_ip.c_str());
  httpd_resp_set_status(req, "302 Found");
  httpd_resp_set_hdr(req, "Location", loc);
  return httpd_resp_send(req, NULL, 0);
}

static String status_json() {
  char buf[400];
  snprintf(buf, sizeof(buf),
           "{\"id\":\"%s\",\"ip\":\"%s\",\"mode\":\"%s\",\"ssid\":\"%s\",\"rssi\":%d,"
           "\"fps\":%.1f,\"sensor\":\"%s\",\"camera_ok\":%s,\"psram\":%s,\"free_heap\":%u,"
           "\"uptime_s\":%lu,\"stream_clients\":%d,\"serial_frames\":%s}",
           HIVECAM_ID, g_ip.c_str(), g_ap_mode ? "ap" : "sta",
           g_ap_mode ? WiFi.softAPSSID().c_str() : WiFi.SSID().c_str(),
           g_ap_mode ? 0 : (int)WiFi.RSSI(), g_fps, g_sensor, g_cam_ok ? "true" : "false",
           psramFound() ? "true" : "false", (unsigned)ESP.getFreeHeap(),
           (unsigned long)(millis() / 1000), (int)g_stream_clients,
           g_serial_frames ? "true" : "false");
  return String(buf);
}

static esp_err_t status_handler(httpd_req_t *req) {
  String s = status_json();
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_send(req, s.c_str(), s.length());
}

static esp_err_t index_handler(httpd_req_t *req) {
  char html[600];
  snprintf(html, sizeof(html),
           "<!doctype html><html><head><meta name=viewport content='width=device-width'>"
           "<title>HiveCam %s</title></head><body style='font-family:sans-serif'>"
           "<h3>HiveCam %s</h3><p><a href=/status>/status</a> | <a href=/capture>/capture</a> | "
           "<a href='http://%s:81/stream'>:81/stream</a></p>"
           "<img src='http://%s:81/stream' style='max-width:100%%'></body></html>",
           HIVECAM_ID, HIVECAM_ID, g_ip.c_str(), g_ip.c_str());
  httpd_resp_set_type(req, "text/html");
  return httpd_resp_send(req, html, strlen(html));
}

static void start_http() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 80;
  cfg.ctrl_port = 32768;
  cfg.max_uri_handlers = 8;
  httpd_uri_t idx = {"/", HTTP_GET, index_handler, NULL};
  httpd_uri_t cap = {"/capture", HTTP_GET, capture_handler, NULL};
  httpd_uri_t st = {"/status", HTTP_GET, status_handler, NULL};
  httpd_uri_t redir = {"/stream", HTTP_GET, stream_redirect_handler, NULL};
  if (httpd_start(&g_http, &cfg) == ESP_OK) {
    httpd_register_uri_handler(g_http, &idx);
    httpd_register_uri_handler(g_http, &cap);
    httpd_register_uri_handler(g_http, &st);
    httpd_register_uri_handler(g_http, &redir);
  } else {
    Serial.println("ERROR: http server on :80 failed");
  }
  cfg.server_port = 81;
  cfg.ctrl_port = 32769;
  httpd_uri_t strm = {"/stream", HTTP_GET, stream_handler, NULL};
  if (httpd_start(&g_stream_http, &cfg) == ESP_OK) {
    httpd_register_uri_handler(g_stream_http, &strm);
    httpd_register_uri_handler(g_stream_http, &cap);
    httpd_register_uri_handler(g_stream_http, &st);
  } else {
    Serial.println("ERROR: http server on :81 failed");
  }
}

// ------------------------------------------------------------------ wifi
static void text_println(const String &s) {
  if (!g_serial_frames) Serial.println(s);
}

static void start_wifi() {
  WiFi.persistent(false);
  bool joined = false;
  String ssid = WIFI_SSID;
  if (ssid.length() > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.setSleep(false);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    text_println("WiFi: joining " + ssid + " (10 s)...");
    uint32_t t0 = millis();
    while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) delay(200);
    joined = WiFi.status() == WL_CONNECTED;
  }
  if (joined) {
    g_ap_mode = false;
    g_ip = WiFi.localIP().toString();
    WiFi.setAutoReconnect(true);
    text_println("WiFi: STA connected, ip=" + g_ip);
  } else {
    WiFi.disconnect(true);
    WiFi.mode(WIFI_AP);
    WiFi.setSleep(false);
    String apName = String("HiveCam-") + HIVECAM_ID;
    WiFi.softAP(apName.c_str(), AP_PASSWORD);
    delay(100);
    g_ap_mode = true;
    g_ip = WiFi.softAPIP().toString();
    text_println("WiFi: AP mode ssid=" + apName + " ip=" + g_ip);
  }
  String host = String("hivecam-") + HIVECAM_ID;
  host.toLowerCase();
  if (MDNS.begin(host.c_str())) MDNS.addService("http", "tcp", 80);
}

// ------------------------------------------------------------------ serial
static void send_serial_frame() {
  if (!g_cam_ok) return;
  camera_fb_t *fb = esp_camera_fb_get();
  if (!fb) return;
  uint8_t hdr[8] = {'H', 'C', 'A', 'M', 0, 0, 0, 0};
  uint32_t n = fb->len;
  hdr[4] = n & 0xff;
  hdr[5] = (n >> 8) & 0xff;
  hdr[6] = (n >> 16) & 0xff;
  hdr[7] = (n >> 24) & 0xff;
  Serial.write(hdr, 8);
  Serial.write(fb->buf, fb->len);
  esp_camera_fb_return(fb);
  count_frame();
}

static String g_cmd;
static void handle_serial_commands() {
  while (Serial.available()) {
    char ch = (char)Serial.read();
    if (ch == '\r') continue;
    if (ch != '\n') {
      if (g_cmd.length() < 40) g_cmd += ch;
      continue;
    }
    String cmd = g_cmd;
    g_cmd = "";
    cmd.trim();
    cmd.toUpperCase();
    if (cmd == "MODE SERIAL") {
      g_serial_frames = true;
    } else if (cmd == "MODE TEXT") {
      g_serial_frames = false;
      Serial.println("\nOK text mode");
    } else if (cmd.startsWith("FPS ")) {
      int f = cmd.substring(4).toInt();
      if (f >= 1 && f <= 10) g_serial_fps = f;
    } else if (cmd == "STATUS") {
      text_println("STATUS " + status_json());
    }
  }
}

// ------------------------------------------------------------------ main
void setup() {
  Serial.setTxBufferSize(16384);
  Serial.begin(115200);
  pinMode(LED_GPIO_NUM, OUTPUT);
  digitalWrite(LED_GPIO_NUM, LOW);  // on while booting
  uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 1500) delay(10);
  text_println(String("\nHiveCam ") + HIVECAM_ID + " booting; psram=" + (psramFound() ? "yes" : "NO") +
               " config=" + (HIVECAM_HAVE_CONFIG ? "wifi_config.h" : "example (AP only)"));
  g_cam_ok = camera_init();
  text_println(String("camera: ") + (g_cam_ok ? "ok " : "FAILED ") + g_sensor);
  start_wifi();
  start_http();
  digitalWrite(LED_GPIO_NUM, HIGH);  // off
}

void loop() {
  static uint32_t last_fps = 0, last_print = 0, last_serial_frame = 0, last_count = 0;
  uint32_t now = millis();

  handle_serial_commands();

  if (now - last_fps >= 1000) {
    uint32_t c = g_frame_counter;
    g_fps = (c - last_count) * 1000.0f / (now - last_fps);
    last_count = c;
    last_fps = now;
    if (!g_ap_mode && WiFi.status() == WL_CONNECTED) g_ip = WiFi.localIP().toString();
  }

  if (now - last_print >= 3000) {
    last_print = now;
    String line = String("HIVECAM id=") + HIVECAM_ID + " ip=" + g_ip + " mode=" + (g_ap_mode ? "ap" : "sta");
    if (g_ap_mode) line += String(" ssid=HiveCam-") + HIVECAM_ID;
    else line += " rssi=" + String(WiFi.RSSI());
    line += " fps=" + String(g_fps, 1) + " sensor=" + g_sensor + " stream=http://" + g_ip + ":81/stream";
    text_println(line);
  }

  if (g_serial_frames && now - last_serial_frame >= (uint32_t)(1000 / g_serial_fps)) {
    last_serial_frame = now;
    send_serial_frame();
  }
  delay(2);
}
