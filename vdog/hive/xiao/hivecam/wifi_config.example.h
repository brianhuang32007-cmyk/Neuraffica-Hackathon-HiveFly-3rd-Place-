// HiveCam WiFi config template.
// Copy to wifi_config.h (git-ignored) and fill in. If wifi_config.h is missing,
// the sketch builds with this file: no STA network, AP-only mode.
#pragma once

// Network to join (station mode), e.g. a phone hotspot the laptop also joins.
// Leave WIFI_SSID empty ("") to skip STA and go straight to access-point mode.
#define WIFI_SSID     ""
#define WIFI_PASSWORD ""

// Fallback access point: SSID is "HiveCam-<HIVECAM_ID>". Password must be >= 8 chars.
#define AP_PASSWORD   "hivecam123"
