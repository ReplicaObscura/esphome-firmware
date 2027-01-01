// The 3 seconds before a wake, to teach "Hey Melody" with the ones that weren't
// meant for her (Lana, 2026-12-30). They stay in this speaker's memory. Only when
// the wake looks false, or the room's TV was on, does the speaker offer them to
// Home Assistant, which answers with an address that works once
// (melody_link/wake_clips.py in home-assistant-config). What is said after the
// wake is never in here.
#pragma once

#include <atomic>
#include <cstring>
#include <string>
#include <vector>

#include "esp_crt_bundle.h"
#include "esp_heap_caps.h"
#include "esp_http_client.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "esphome/components/microphone/microphone_source.h"
#include "esphome/core/helpers.h"
#include "esphome/core/log.h"

namespace wake_clip {

static const char *const TAG = "wake_clip";
// 16 kHz, 16 bits, one channel: what the wake word model hears
static const size_t SIZE = 3 * 16000 * 2;

enum class State : uint8_t {
  OFF,        // nothing is kept
  RECORDING,  // the last 3 seconds, over and over
  HELD,       // the wake: nothing new is written
  OFFERED,    // Home Assistant may ask for it
  SENDING,
};

inline uint8_t *buffer = nullptr;
inline size_t head = 0;    // the next byte, also the oldest one once it has gone round
inline size_t filled = 0;
inline std::atomic<State> state{State::OFF};
inline std::atomic<bool> enabled{false};  // the switch
inline std::string address;
inline std::string result;  // how the last try went, for Home Assistant. Not read while SENDING.
inline std::atomic<bool> sent{false};

inline void forget() {
  // Zeros, so that nothing old is left when the switch is off
  memset(buffer, 0, SIZE);
  head = filled = 0;
  state = enabled ? State::RECORDING : State::OFF;
}

// Runs in the microphone's task
inline void on_sound(const std::vector<uint8_t> &data) {
  if (state != State::RECORDING || data.size() > SIZE) return;
  const size_t first = std::min(data.size(), SIZE - head);
  memcpy(buffer + head, data.data(), first);
  memcpy(buffer, data.data() + first, data.size() - first);
  head = (head + data.size()) % SIZE;
  filled = std::min(filled + data.size(), SIZE);
}

inline void setup(esphome::microphone::MicrophoneSource *source) {
  esphome::RAMAllocator<uint8_t> memory(esphome::RAMAllocator<uint8_t>::ALLOC_EXTERNAL);
  buffer = memory.allocate(SIZE);
  if (buffer == nullptr) {
    ESP_LOGW(TAG, "No memory for it");
    return;
  }
  source->add_data_callback([](const std::vector<uint8_t> &data) { on_sound(data); });
}

inline void enable(bool on) {
  enabled = on;
  // The one being sent goes when it has been sent
  if (buffer == nullptr || state == State::SENDING || (on && state != State::OFF)) return;
  state = State::OFF;
  forget();
}

inline void hold() {
  State recording = State::RECORDING;
  state.compare_exchange_strong(recording, State::HELD);
}

// The wake was for her, or nobody asked for the clip in time
inline void release(bool offered_too) {
  if (state == State::HELD || (offered_too && state == State::OFFERED)) forget();
}

// Whether there is a clip to offer
inline bool offer() {
  State held = State::HELD;
  return state.compare_exchange_strong(held, State::OFFERED);
}

inline bool send_all(esp_http_client_handle_t client, const uint8_t *data, size_t size) {
  while (size > 0) {
    const int sent = esp_http_client_write(client, reinterpret_cast<const char *>(data), std::min<size_t>(size, 4096));
    if (sent <= 0) return false;
    data += sent;
    size -= sent;
  }
  return true;
}

// In a task of its own, because it can take a few seconds. A clip that didn't get
// there stays OFFERED, so that it can be tried again.
inline void send_task(void *) {
  {
    esp_http_client_config_t config = {};
    config.url = address.c_str();
    config.method = HTTP_METHOD_POST;
    config.timeout_ms = 10000;
    config.crt_bundle_attach = esp_crt_bundle_attach;
    esp_http_client_handle_t client = esp_http_client_init(&config);
    const char *step = "start";
    esp_err_t error = ESP_FAIL;
    int status = 0;
    if (client != nullptr) {
      esp_http_client_set_header(client, "Content-Type", "application/octet-stream");
      const size_t oldest = filled == SIZE ? head : 0;
      step = "connect";
      error = esp_http_client_open(client, filled);
      if (error == ESP_OK) {
        step = "send";
        if (send_all(client, buffer + oldest, filled - oldest) && send_all(client, buffer, oldest)) {
          step = "answer";
          if (esp_http_client_fetch_headers(client) >= 0) status = esp_http_client_get_status_code(client);
        }
      }
      esp_http_client_cleanup(client);
    }
    sent = status == 200;
    if (sent) {
      result = "Sent";
    } else {
      char text[120];
      snprintf(text, sizeof(text), "Failed: %s, %s, HTTP %d, %u bytes", step, esp_err_to_name(error), status,
               static_cast<unsigned>(filled));
      result = text;
    }
  }
  if (sent) {
    forget();
  } else {
    state = State::OFFERED;
  }
  vTaskDelete(nullptr);
}

inline bool sending() { return state == State::SENDING; }
// Whether there is a clip that Home Assistant asked for and doesn't have yet
inline bool waiting() { return state == State::OFFERED; }

inline void send(const std::string &url) {
  State offered = State::OFFERED;
  if (!state.compare_exchange_strong(offered, State::SENDING)) return;
  address = url;
  sent = false;
  // The stack has to be in the chip's own memory, which is scarce while she listens. ESPHome reads
  // her answers over an encrypted connection with 5 KB.
  if (xTaskCreate(send_task, "wake_clip", 6144, nullptr, 1, nullptr) != pdPASS) {
    char text[80];
    snprintf(text, sizeof(text), "Failed: no memory, largest piece %u",
             static_cast<unsigned>(heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)));
    result = text;
    state = State::OFFERED;
  }
}

}  // namespace wake_clip
