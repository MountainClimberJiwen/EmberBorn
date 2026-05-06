// main/ws_audio.c
// WebSocket 音频发送与接收模块
#define MINIMP3_IMPLEMENTATION
#include <string.h>
#include <stdlib.h>
#include <mbedtls/base64.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_websocket_client.h"
#include "esp_log.h"
#include "cJSON.h"
#include "ws_audio.h"
#include "i2s_spk.h"

static const char *TAG = "WS_AUDIO";

// ===== minimp3 解码器 =====
#include "minimp3.h"

#define MP3_BUF_SIZE    (16 * 1024)   // MP3 输入缓冲区（16KB）
#define PCM_BUF_SIZE    (32 * 1024)  // PCM 输出缓冲区（32KB）
#define MAX_AUDIO_SIZE  (256 * 1024)  // 单次最大音频（256KB）
#define MAX_PCM_CHUNKS  16            // I2S 写队列深度

// 全局状态
static bool s_is_playing = false;
static bool s_abort_requested = false;

// ===== 内部：MP3 解码流 =====
typedef struct {
    mp3dec_t dec;
    uint8_t mp3_buf[MP3_BUF_SIZE];
    size_t mp3_len;
    int16_t pcm_buf[PCM_BUF_SIZE / 2];
    size_t pcm_len;   // PCM 样本数（16bit）
    int channels;     // 通道数（解码时更新）
} mp3_stream_t;

static void mp3_stream_init(mp3_stream_t *s)
{
    memset(s, 0, sizeof(*s));
    mp3dec_init(&s->dec);
}

static size_t mp3_feed(mp3_stream_t *s, const uint8_t *data, size_t len)
{
    // 追加数据到缓冲区
    if (s->mp3_len + len > MP3_BUF_SIZE) {
        ESP_LOGW(TAG, "MP3 缓冲区满，丢弃旧数据");
        // 平移：保留最后1KB
        size_t keep = 1024;
        if (s->mp3_len > keep) {
            memcpy(s->mp3_buf, s->mp3_buf + s->mp3_len - keep, keep);
            s->mp3_len = keep;
        }
    }
    memcpy(s->mp3_buf + s->mp3_len, data, len);
    s->mp3_len += len;
    return s->mp3_len;
}

static size_t mp3_decode_one_frame(mp3_stream_t *s)
{
    mp3dec_frame_info_t info;
    int samples = mp3dec_decode_frame(
        &s->dec,
        s->mp3_buf,
        s->mp3_len,
        s->pcm_buf,
        &info
    );

    if (info.frame_bytes == 0) {
        return 0;  // 需要更多数据
    }

    // 记录通道数（用于字节计算）
    s->channels = info.channels;

    // 消费已解码的帧
    if (info.frame_bytes < s->mp3_len) {
        memmove(s->mp3_buf, s->mp3_buf + info.frame_bytes,
                s->mp3_len - info.frame_bytes);
        s->mp3_len -= info.frame_bytes;
    } else {
        s->mp3_len = 0;
    }

    return samples;  // 返回样本数（*通道数 * 2 = 实际字节）
}

// ===== 内部：发送音频到服务器 =====
static esp_err_t send_audio_payload(esp_websocket_client_handle_t client,
                                      const uint8_t *pcm_buf, size_t pcm_len)
{
    // 计算需要的 base64 编码输出大小
    size_t b64_len = ((pcm_len + 2) / 3) * 4 + 1;
    char *b64 = malloc(b64_len);
    if (!b64) return ESP_ERR_NO_MEM;

    // 生成 WAV header + PCM
    size_t wav_size = 44 + pcm_len;
    uint8_t *wav = malloc(wav_size);
    if (!wav) {
        free(b64);
        return ESP_ERR_NO_MEM;
    }

    // 简单的 WAV header
    memcpy(wav, "RIFF", 4);
    *(uint32_t *)(wav + 4) = 36 + pcm_len;
    memcpy(wav + 8, "WAVE", 4);
    memcpy(wav + 12, "fmt ", 4);
    *(uint32_t *)(wav + 16) = 16;            // fmt chunk size
    *(uint16_t *)(wav + 20) = 1;             // PCM format
    *(uint16_t *)(wav + 22) = 1;             // mono
    *(uint32_t *)(wav + 24) = 16000;         // sample rate
    *(uint32_t *)(wav + 28) = 32000;         // byte rate
    *(uint16_t *)(wav + 32) = 2;             // block align
    *(uint16_t *)(wav + 34) = 16;            // bits per sample
    memcpy(wav + 36, "data", 4);
    *(uint32_t *)(wav + 40) = pcm_len;
    memcpy(wav + 44, pcm_buf, pcm_len);

    esp_err_t ret = ESP_FAIL;

    // base64 编码
    size_t b64_out = 0;
    mbedtls_base64_encode((uint8_t *)b64, b64_len, &b64_out, wav, wav_size);

    // 构建 JSON payload
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "input_audio_b64", b64);
    cJSON_AddStringToObject(root, "input_audio_format", "wav");
    cJSON_AddStringToObject(root, "udp_host", WS_UDP_HOST);
    cJSON_AddNumberToObject(root, "udp_port", WS_UDP_PORT);
    cJSON_AddNumberToObject(root, "frame_ms", WS_FRAME_MS);
    cJSON_AddNumberToObject(root, "speed", WS_SPEED);
    cJSON_AddNumberToObject(root, "tail_silence_ms", WS_TAIL_SILENCE);
    cJSON_AddNumberToObject(root, "listen_seconds", WS_LISTEN_SEC);
    cJSON_AddNumberToObject(root, "idle_timeout", WS_IDLE_TIMEOUT);
    cJSON_AddNumberToObject(root, "merge_segments", 1);

    char *json_str = cJSON_PrintUnformatted(root);
    if (json_str) {
        int len = strlen(json_str);
        int sent = esp_websocket_client_send_text(client, json_str, len, portMAX_DELAY);
        ESP_LOGI(TAG, "发送音频 JSON: %d bytes (原始 PCM=%d bytes)", len, pcm_len);
        ret = (sent == len) ? ESP_OK : ESP_FAIL;
        free(json_str);
    }

    cJSON_Delete(root);
    free(wav);
    free(b64);
    return ret;
}

// ===== WebSocket 事件处理 =====
static void websocket_event_handler(void *handler_args,
                                     esp_event_base_t base,
                                     int32_t event_id,
                                     void *event_data)
{
    esp_websocket_event_data_t *data = (esp_websocket_event_data_t *)event_data;
    mp3_stream_t *mp3 = (mp3_stream_t *)handler_args;

    // 安全检查：确保 mp3 指针有效
    if (!mp3 || !data || !data->data_ptr) {
        ESP_LOGW(TAG, "WebSocket 事件数据无效，跳过");
        return;
    }

    switch (event_id) {
    case WEBSOCKET_EVENT_CONNECTED:
        ESP_LOGI(TAG, "WebSocket 已连接");
        break;

    case WEBSOCKET_EVENT_DISCONNECTED:
        ESP_LOGI(TAG, "WebSocket 断开连接");
        // 注意：不断言 s_is_playing，由主循环处理超时
        break;

    case WEBSOCKET_EVENT_DATA: {
        if (s_abort_requested) return;
        if (data->data_len == 0) break;

        // 限制日志长度，避免输出太长
        ESP_LOGI(TAG, "收到服务器消息: %d bytes", data->data_len);

        // 尝试解析 JSON
        cJSON *root = cJSON_ParseWithLength((const char *)data->data_ptr,
                                             data->data_len);
        if (!root) {
            // 非 JSON 格式，打印原始内容（截断）
            ESP_LOGW(TAG, "服务器返回非JSON内容: %.*s",
                     (int)data->data_len > 100 ? 100 : (int)data->data_len,
                     (const char *)data->data_ptr);
            break;
        }

        const char *type = cJSON_GetStringValue(cJSON_GetObjectItem(root, "type"));

        if (type && strcmp(type, "text.delta") == 0) {
            cJSON *txt = cJSON_GetObjectItem(root, "text");
            if (txt && txt->valuestring) {
                printf("%s", txt->valuestring);
            }
        }
        else if (type && strcmp(type, "text.done") == 0) {
            cJSON *txt = cJSON_GetObjectItem(root, "text");
            if (txt && txt->valuestring) {
                printf("\n[AI 回复] %s\n", txt->valuestring);
            }
        }
        else if (type && (strcmp(type, "audio.segment") == 0 ||
                          strcmp(type, "audio.chunk") == 0)) {
            cJSON *data_obj = cJSON_GetObjectItem(root, "data");
            if (data_obj && data_obj->valuestring) {
                const char *b64 = data_obj->valuestring;
                size_t b64_len = strlen(b64);
                if (b64_len == 0) {
                    ESP_LOGW(TAG, "收到空音频数据");
                    cJSON_Delete(root);
                    break;
                }
                // base64 解码：输出大小约为输入的 3/4
                size_t raw_len = (b64_len * 3) / 4 + 1;
                uint8_t *raw = malloc(raw_len);
                if (!raw) {
                    ESP_LOGE(TAG, "音频解码内存分配失败");
                    cJSON_Delete(root);
                    return;
                }
                size_t out_len = 0;
                int mb_err = mbedtls_base64_decode(
                    raw, raw_len, &out_len,
                    (const uint8_t *)b64, b64_len
                );

                if (mb_err == 0 && out_len > 0) {
                    // 喂给 MP3 解码器（安全检查 mp3 指针）
                    if (mp3 && mp3->mp3_len < MP3_BUF_SIZE) {
                        mp3_feed(mp3, raw, out_len);

                        // 解码所有可解码的帧
                        int16_t pcm_out[8192];
                        size_t total_decoded = 0;
                        while (mp3->mp3_len > 0 && total_decoded < sizeof(pcm_out)) {
                            size_t samples = mp3_decode_one_frame(mp3);
                            if (samples == 0) break;

                            size_t copy_len = samples * sizeof(int16_t);
                            // 安全边界检查
                            if (total_decoded + copy_len > sizeof(pcm_out)) {
                                ESP_LOGW(TAG, "PCM输出缓冲区不足，截断");
                                break;
                            }
                            memcpy((uint8_t *)pcm_out + total_decoded,
                                   mp3->pcm_buf, copy_len);
                            total_decoded += copy_len;
                        }

                        if (total_decoded > 0) {
                            int written = i2s_spk_write((uint8_t *)pcm_out,
                                                         total_decoded,
                                                         pdMS_TO_TICKS(100));
                            if (written > 0) {
                                ESP_LOGD(TAG, "解码播放 %d bytes", written);
                            }
                        }
                    } else {
                        ESP_LOGW(TAG, "MP3 流已满，丢弃音频数据片");
                    }
                } else {
                    ESP_LOGW(TAG, "base64解码失败: err=%d, len=%d->%d",
                             mb_err, b64_len, out_len);
                }
                free(raw);
            }
        }
        else if (type && strcmp(type, "audio.done") == 0) {
            ESP_LOGI(TAG, "AI 音频播放完成");
            s_is_playing = false;
        }
        else if (type && strcmp(type, "done") == 0) {
            ESP_LOGI(TAG, "WebSocket 会话结束（done）");
            s_is_playing = false;
        }
        else if (type && strcmp(type, "error") == 0) {
            cJSON *err_obj = cJSON_GetObjectItem(root, "message");
            ESP_LOGE(TAG, "服务器错误: %s",
                     err_obj ? err_obj->valuestring : "未知");
            s_is_playing = false;
        }
        else if (type && strcmp(type, "bridge.start") == 0) {
            ESP_LOGI(TAG, "[服务器] bridge.start");
        }
        else if (type && strcmp(type, "bridge.received") == 0) {
            cJSON *bytes = cJSON_GetObjectItem(root, "bytes");
            ESP_LOGI(TAG, "[服务器] bridge.received bytes=%d",
                     bytes ? bytes->valueint : -1);
        }
        else if (type && strcmp(type, "bridge.decoded") == 0) {
            ESP_LOGI(TAG, "[服务器] bridge.decoded");
        }
        else if (type && strcmp(type, "bridge.done") == 0) {
            ESP_LOGI(TAG, "[服务器] bridge.done — AI 未生成回复");
        }
        else if (type) {
            ESP_LOGI(TAG, "[服务器] type=%s", type);
        }

        cJSON_Delete(root);
        break;
    }

    case WEBSOCKET_EVENT_ERROR:
        ESP_LOGE(TAG, "WebSocket 错误");
        s_is_playing = false;
        break;

    default:
        break;
    }
}

esp_err_t ws_audio_dialog(const uint8_t *pcm_buf, size_t pcm_len)
{
    if (s_is_playing) {
        ESP_LOGW(TAG, "上次对话尚未结束，等待...");
        return ESP_ERR_INVALID_STATE;
    }

    s_is_playing = true;
    s_abort_requested = false;

    // 从 PSRAM 分配 mp3_stream，避免栈溢出
    mp3_stream_t *mp3 = heap_caps_malloc(sizeof(mp3_stream_t), MALLOC_CAP_SPIRAM);
    if (!mp3) {
        ESP_LOGE(TAG, "MP3 流分配失败！");
        s_is_playing = false;
        return ESP_ERR_NO_MEM;
    }
    mp3_stream_init(mp3);

    esp_websocket_client_config_t cfg = {
        .uri = WS_SERVER_URL,
        .network_timeout_ms = 30000,
        .disable_auto_reconnect = false,
    };

    esp_websocket_client_handle_t client = esp_websocket_client_init(&cfg);
    if (!client) {
        ESP_LOGE(TAG, "WebSocket 客户端初始化失败");
        free(mp3);
        s_is_playing = false;
        return ESP_FAIL;
    }

    esp_websocket_register_events(client, WEBSOCKET_EVENT_ANY,
                                   websocket_event_handler, mp3);

    ESP_LOGI(TAG, "正在连接服务器...");
    esp_err_t ret = esp_websocket_client_start(client);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "WebSocket 启动失败: %s", esp_err_to_name(ret));
        esp_websocket_client_destroy(client);
        free(mp3);
        s_is_playing = false;
        return ret;
    }

    // 等待连接建立
    vTaskDelay(pdMS_TO_TICKS(1000));

    // 发送音频
    ESP_LOGI(TAG, "发送音频: %d bytes", pcm_len);
    ret = send_audio_payload(client, pcm_buf, pcm_len);
    if (ret != ESP_OK) {
        ESP_LOGE(TAG, "发送音频失败");
        esp_websocket_client_stop(client);
        esp_websocket_client_destroy(client);
        free(mp3);
        s_is_playing = false;
        return ret;
    }

    // 等待播放完毕（收到 done 消息或超时）
    int wait_cnt = 0;
    const int max_wait = 180;  // 最多等3分钟（服务器处理大音频可能需要时间）
    ESP_LOGI(TAG, "等待服务器响应（最多 %d 秒）...", max_wait);
    while (s_is_playing && wait_cnt < max_wait && !s_abort_requested) {
        vTaskDelay(pdMS_TO_TICKS(1000));
        wait_cnt++;
        // 每30秒打印一次进度
        if (wait_cnt % 30 == 0) {
            ESP_LOGI(TAG, "仍在等待... (%d/%d 秒)", wait_cnt, max_wait);
        }
    }

    if (wait_cnt >= max_wait) {
        ESP_LOGW(TAG, "等待超时（%d 秒），强制结束", max_wait);
    } else {
        ESP_LOGI(TAG, "服务器处理完成（耗时 %d 秒）", wait_cnt);
    }

    // 播放静音清理
    i2s_spk_flush();

    esp_websocket_client_stop(client);
    esp_websocket_client_destroy(client);
    free(mp3);  // 释放 PSRAM 分配的 mp3_stream

    s_is_playing = false;
    ESP_LOGI(TAG, "对话会话结束");
    return ESP_OK;
}

bool ws_audio_is_playing(void)
{
    return s_is_playing;
}

void ws_audio_abort(void)
{
    s_abort_requested = true;
    s_is_playing = false;
}
