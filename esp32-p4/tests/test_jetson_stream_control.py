"""Run the firmware's actual control functions with deterministic host events.

Requires GCC on PATH; no ESP-IDF installation or connected board is needed.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


def firmware_function(source, name):
    start = re.search(rf"^static \w+ {name}\(", source, re.MULTILINE).start()
    opening = source.index("{", start)
    depth = 1
    cursor = opening + 1
    while depth:
        depth += (source[cursor] == "{") - (source[cursor] == "}")
        cursor += 1
    return source[start:cursor]


BUTTON_STATE_HARNESS = r"""
typedef enum { BTN_IDLE, BTN_POSITIONING, BTN_TRANSLATING } btn_state_t;
typedef int portMUX_TYPE;

#define taskENTER_CRITICAL(lock) assert((*lock)++ == 0)
#define taskEXIT_CRITICAL(lock) assert(--(*lock) == 0)

static portMUX_TYPE s_stream_state_lock;
static volatile btn_state_t s_btn_state = BTN_IDLE;
static volatile bool s_streaming, s_stop_requested;
"""


HARNESS = r"""
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <setjmp.h>
#include <stdlib.h>
#include <string.h>
""" + BUTTON_STATE_HARNESS + r"""

typedef void *TaskHandle_t;
typedef unsigned TickType_t;
typedef int esp_err_t;
typedef struct { uint32_t index, len; int64_t encoded_us; } encoded_frame_t;
typedef struct {
  uint32_t encoded_buffer_count;
  const uint8_t *encoded_buffer[1];
} stream_ctx_t;
typedef struct {
  uint64_t pin_bit_mask;
  int mode, pull_up_en, pull_down_en, intr_type;
} gpio_config_t;

#define CONFIG_EXAMPLE_RECONNECT_DELAY_MS 1000
#define CONFIG_EXAMPLE_JETSON_IP "10.42.0.1"
#define CONFIG_EXAMPLE_JETSON_PORT 5000
#define CONFIG_EXAMPLE_STREAM_BUTTON_GPIO 2
#define CONFIG_EXAMPLE_STATS_INTERVAL_SEC 5
#define BUTTON_DEBOUNCE_MS 200
#define STREAM_FRAME_HEADER_SIZE 4
#define GPIO_IS_VALID_GPIO(pin) ((pin) >= 0 && (pin) < 55)
#define GPIO_MODE_INPUT 0
#define GPIO_PULLUP_ENABLE 1
#define GPIO_PULLDOWN_DISABLE 0
#define GPIO_INTR_DISABLE 0
#define SHUT_RDWR 2
#define ESP_OK 0
#define ESP_FAIL -1
#define pdTRUE 1
#define pdPASS 1
#define portMAX_DELAY 0xffffffffU
#define pdMS_TO_TICKS(ms) (ms)
#define ESP_ERROR_CHECK(result) assert((result) == 0)
#define ESP_LOGI(tag, ...) log_info(__VA_ARGS__)
#define ESP_LOGE(...) ((void)0)
#define ESP_LOGW(...) (++warnings)
#define ESP_RETURN_ON_ERROR(call, ...) do { \
  esp_err_t result = (call); \
  if (result != ESP_OK) return result; \
} while (0)

enum { BUTTON_EVENTS, RESTART_DURING_CLEANUP, CANCEL_THEN_RESTART,
       CANCEL_AND_STOP, START_ON_OPEN_CONNECTION, START_DURING_CONNECT };
static int scenario, connects, sessions, waits, warnings, notifications;
static int shutdowns, queue_reads;
static TickType_t ticks;
static jmp_buf finished;
static volatile int s_sock = -1;
static volatile bool s_capture_running;
static volatile uint32_t s_encoded_frames;
static TaskHandle_t s_stream_task_handle;
static int s_encoded_queue, s_available_buffers;
static const uint8_t video_payload[] = {0x65};
static const uint8_t video_frame[] = {0, 0, 0, 1, 0x65};
static const uint8_t start_frame[] = {
  0, 0, 0, 12, 'A', 'S', 'L', 'C', 'T', 'L', ' ', 'S', 'T', 'A', 'R', 'T'
};
static uint8_t wire[sizeof(start_frame) + 2 * sizeof(video_frame)];
static size_t wire_len;
static stream_ctx_t context = {
  .encoded_buffer_count = 1, .encoded_buffer = {video_payload}
};

static void log_info(const char *format, ...) { (void)format; }
static TaskHandle_t xTaskGetCurrentTaskHandle(void) { return (void *)1; }
static void xTaskNotifyGive(TaskHandle_t task) {
  assert(task == xTaskGetCurrentTaskHandle());
  assert(s_stream_state_lock == 0);
  ++notifications;
}
static unsigned ulTaskNotifyTake(int clear, unsigned timeout) {
  assert(clear == pdTRUE && timeout == portMAX_DELAY);
  if (++waits > 1) longjmp(finished, 1);
  return 1;
}
static void vTaskDelay(unsigned delay) {
  if (scenario != BUTTON_EVENTS) return;

  ticks += delay;
  switch (ticks) {
  case 250:
    assert(s_btn_state == BTN_IDLE && !s_streaming);
    assert(notifications == 0 && shutdowns == 0);
    break;
  case 275:
    assert(s_btn_state == BTN_POSITIONING && s_streaming && !s_stop_requested);
    assert(notifications == 1 && shutdowns == 0);
    s_sock = 42;  /* The connection may open while the user gets into frame. */
    break;
  case 575:
    assert(s_btn_state == BTN_TRANSLATING && s_streaming && !s_stop_requested);
    assert(notifications == 1 && shutdowns == 0 && s_sock == 42);
    break;
  case 875:
    assert(s_btn_state == BTN_IDLE && !s_streaming && s_stop_requested);
    assert(notifications == 1 && shutdowns == 1);
    break;
  case 1175:
    assert(s_btn_state == BTN_POSITIONING && s_streaming && s_stop_requested);
    assert(notifications == 2 && shutdowns == 1 && wire_len == 0);
    longjmp(finished, 1);
  }
}
static TickType_t xTaskGetTickCount(void) { return ticks; }
static int gpio_config(const gpio_config_t *config) {
  assert(config->pin_bit_mask == (1ULL << 2));
  assert(config->pull_up_en == GPIO_PULLUP_ENABLE);
  return 0;
}
static int gpio_get_level(int gpio) {
  assert(gpio == 2);
  /* Four active-low presses, with enough release time for debouncing. */
  return (ticks >= 250 && ticks < 300) ||
         (ticks >= 550 && ticks < 600) ||
         (ticks >= 850 && ticks < 900) ||
         (ticks >= 1150 && ticks < 1200) ? 0 : 1;
}
static int shutdown(int sock, int how) {
  assert(sock == s_sock && how == SHUT_RDWR);
  ++shutdowns;
  return 0;
}
static int close(int sock) { (void)sock; return 0; }
static void stop_current_session(void) {
  s_btn_state = BTN_IDLE;
  s_streaming = false;
  s_stop_requested = true;
}
static int connect_jetson(void) {
  assert(s_streaming && !s_stop_requested);
  ++connects;
  if (connects == 1 &&
      (scenario == CANCEL_THEN_RESTART || scenario == CANCEL_AND_STOP)) {
    stop_current_session();
    if (scenario == CANCEL_THEN_RESTART) {
      s_btn_state = BTN_POSITIONING;
      s_streaming = true;
    }
    return -1;
  }
  if (scenario == START_DURING_CONNECT) {
    if (connects == 1) {
      assert(s_btn_state == BTN_POSITIONING);
      s_btn_state = BTN_TRANSLATING;
    } else {
      assert(s_btn_state == BTN_TRANSLATING);
    }
  }
  return 41 + connects;
}
static int send(int sock, const uint8_t *data, size_t len, int flags) {
  assert(scenario != BUTTON_EVENTS && sock == s_sock && flags == 0);
  if (scenario == START_DURING_CONNECT && sessions == 1 &&
      wire_len == sizeof(start_frame)) {
    /* Simulate a disconnect after a successful START. */
    return 0;
  }
  size_t chunk = len > 2 ? 2 : len;
  assert(wire_len + chunk <= sizeof(wire));
  memcpy(wire + wire_len, data, chunk);
  wire_len += chunk;
  return (int)chunk;
}
static int64_t esp_timer_get_time(void) { return 0; }
static unsigned uxQueueMessagesWaiting(int queue) { (void)queue; return 0; }
static void xQueueReset(int queue) {
  (void)queue;
  wire_len = 0;
  queue_reads = 0;
}
static int xSemaphoreTake(int semaphore, unsigned timeout) {
  (void)semaphore; (void)timeout; return 0;
}
static void xSemaphoreGive(int semaphore) { (void)semaphore; }
static void capture_task(void *arg) { (void)arg; }
static int xTaskCreate(void (*task)(void *), const char *name, unsigned stack,
                       void *arg, unsigned priority, TaskHandle_t *handle) {
  (void)task; (void)name; (void)stack; (void)arg; (void)priority; (void)handle;
  s_capture_running = false;
  return pdPASS;
}
static void video_fb_return(stream_ctx_t *ctx, uint32_t index) {
  assert(index < ctx->encoded_buffer_count);
}
static esp_err_t video_start(stream_ctx_t *ctx) {
  assert(ctx == &context && s_streaming && !s_stop_requested);
  ++sessions;
  return ESP_OK;
}
static void video_stop(stream_ctx_t *ctx) {
  assert(ctx == &context && s_stop_requested);
  if (scenario == RESTART_DURING_CLEANUP && sessions == 1) {
    /* The fourth press arrives before the old pipeline finishes stopping. */
    s_btn_state = BTN_POSITIONING;
    s_streaming = true;
  }
}
static void drain_encoded_queue(stream_ctx_t *ctx) { (void)ctx; }
static int xQueueReceive(int queue, encoded_frame_t *frame, unsigned timeout) {
  (void)queue;
  assert(timeout == 100);
  ++queue_reads;

  if (scenario == START_ON_OPEN_CONNECTION) {
    if (queue_reads == 1) {
      assert(wire_len == 0);
    } else if (queue_reads == 2) {
      assert(wire_len == sizeof(video_frame));
      assert(memcmp(wire, video_frame, sizeof(video_frame)) == 0);
      s_btn_state = BTN_TRANSLATING;
      return 0;
    } else if (queue_reads == 3) {
      assert(wire_len == sizeof(video_frame) + sizeof(start_frame));
      assert(memcmp(wire + sizeof(video_frame), start_frame, sizeof(start_frame)) == 0);
    } else {
      assert(wire_len == sizeof(wire));
      assert(memcmp(wire + wire_len - sizeof(video_frame), video_frame,
                    sizeof(video_frame)) == 0);
      stop_current_session();
      return 0;
    }
  } else if (scenario == START_DURING_CONNECT) {
    if (queue_reads == 1) {
      assert(wire_len == sizeof(start_frame));
      assert(memcmp(wire, start_frame, sizeof(start_frame)) == 0);
    } else {
      assert(sessions == 2 && wire_len == sizeof(start_frame) + sizeof(video_frame));
      assert(memcmp(wire + sizeof(start_frame), video_frame, sizeof(video_frame)) == 0);
      stop_current_session();
      return 0;
    }
  } else {
    stop_current_session();
    return 0;
  }
  *frame = (encoded_frame_t){ .index = 0, .len = sizeof(video_payload) };
  return pdTRUE;
}
"""

CHECKS = r"""
int main(void) {
  scenario = BUTTON_EVENTS;
  if (setjmp(finished) == 0) button_task((void *)1);

  for (scenario = RESTART_DURING_CLEANUP;
       scenario <= START_DURING_CONNECT; ++scenario) {
    connects = sessions = waits = warnings = 0;
    s_btn_state = BTN_POSITIONING;
    s_streaming = true;
    s_stop_requested = false;
    s_sock = -1;
    if (setjmp(finished) == 0) stream_task(&context);
    assert(s_btn_state == BTN_IDLE && !s_streaming && s_stop_requested);
    assert(s_sock == -1 && s_stream_state_lock == 0);
    if (scenario == CANCEL_AND_STOP) {
      assert(connects == 1 && sessions == 0 && warnings == 0);
    } else if (scenario == CANCEL_THEN_RESTART) {
      assert(connects == 2 && sessions == 1 && warnings == 0);
    } else if (scenario == RESTART_DURING_CLEANUP) {
      assert(connects == 2 && sessions == 2 && warnings == 0);
    } else if (scenario == START_ON_OPEN_CONNECTION) {
      assert(connects == 1 && sessions == 1 && warnings == 0);
    } else {
      assert(connects == 2 && sessions == 2 && warnings == 1);
    }
  }
  return 0;
}
"""


class JetsonStreamControlTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("gcc"), "requires GCC on PATH")
    def test_button_cycle_and_start_frame(self):
        source = (Path(__file__).parents[1] / "main/h264_stream_main.c").read_text()
        control = "\n".join(
            firmware_function(source, name)
            for name in (
                "stop_on_video_error", "send_all", "send_frame", "run_connection",
                "stream_task", "button_task",
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            harness = Path(directory) / "control.c"
            executable = Path(directory) / ("control.exe" if os.name == "nt" else "control")
            harness.write_text(HARNESS + control + CHECKS)
            compilation = subprocess.run(
                [shutil.which("gcc"), "-std=c11", "-Wall", "-Wextra", "-Werror",
                 str(harness), "-o", str(executable)],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(compilation.returncode, 0, compilation.stderr)
            subprocess.run([str(executable)], check=True, timeout=5)


if __name__ == "__main__":
    unittest.main()
