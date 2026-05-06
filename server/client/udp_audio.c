// main/udp_audio.c
// UDP 音频发送与接收模块（匹配服务器 udp_server.py 协议）
#define MINIMP3_IMPLEMENTATION
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_log.h"
#include "lwip/sockets.h"
#include "lwip/netdb.h"
#include "udp_audio.h"
#include "i2s_spk.h"

static const char *TAG = "UDP_AUDIO";

// ===== minimp3 解码器 =====
#include "minimp3.h"

#define MP3_BUF_SIZE   (16 * 1024)   // MP3 输入缓冲区（16KB）
#define PCM_BUF_SIZE   (32 * 1024)   // PCM 输出缓冲区（32KB）
#define UDP_RECV_BUF   1500           // UDP 接收缓冲区（MTU）
#define RECV_TIMEOUT   100             // 接收超时（毫秒）
#define MAX_SILENCE_UDP 5000         // 最多等待5秒无数据则认为结束
#define SERVER_PORT   10086           // 服务器UDP端口（udp_server.py 第97行）

// 全局状态
static bool s_is_playing = false;
static bool s_abort_requested = false;

// ===== MP3 解码流 =====
typedef struct {
    mp3dec_t dec;
    uint8_t mp3_buf[MP3_BUF_SIZE];
    size_t mp3_len;
    int16_t pcm_buf[PCM_BUF_SIZE / 2];
    int channels;
} mp3_stream_t;

static void mp3_stream_init(mp3_stream_t *s)
{
    memset(s, 0, sizeof(*s));
    mp3dec_init(&s->dec);
}

static size_t mp3_feed(mp3_stream_t *s, const uint8_t *data, size_t len)
{
    if (s->mp3_len + len > MP3_BUF_SIZE) {
        ESP_LOGW(TAG, "MP3 缓冲区满，丢弃旧数据");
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
    int samples = mp3dec_decode_frame(&s->dec, s->mp3_buf, s->mp3_len,
                                       s->pcm_buf, &info);
    if (info.frame_bytes == 0) return 0;
    s->channels = info.channels;
    if (info.frame_bytes < s->mp3_len) {
        memmove(s->mp3_buf, s->mp3_buf + info.frame_bytes,
                s->mp3_len - info.frame_bytes);
        s->mp3_len -= info.frame_bytes;
    } else {
        s->mp3_len = 0;
    }
    return samples;
}

// ===== 解析服务器回复 =====
// 服务器发送两种格式：
//   1) JSON消息:  "JSON:{"type":"llm.delta",...}"
//   2) 音频数据:  "AUD0" + seq(4B big-endian) + total(4B big-endian) + MP3 payload

static void handle_server_packet(const uint8_t *data, size_t len,
                                  mp3_stream_t *mp3)
{
    if (len < 5) return;

    // 判断是 JSON 消息还是音频数据
    if (memcmp(data, "JSON:", 5) == 0) {
        // JSON 消息
        const char *json_str = (const char *)data + 5;
        size_t json_len = len - 5;
        // 简单提取 type 字段（不用完整cJSON解析，节省内存）
        if (strstr((const char *)json_str, "\"type\":\"llm.delta\"") ||
            strstr((const char *)json_str, "\"type\":\"tts.stream.start\"")) {
            // 有音频即将到来
            ESP_LOGD(TAG, "[JSON] %.*s", (int)json_len, json_str);
        } else if (strstr((const char *)json_str, "\"type\":\"tts.stream.done\"")) {
            ESP_LOGI(TAG, "[服务器] TTS流式传输完成");
        } else if (strstr((const char *)json_str, "\"type\":\"llm.stream.done\"")) {
            ESP_LOGI(TAG, "[服务器] LLM流式传输完成");
        } else {
            ESP_LOGD(TAG, "[JSON] %.*s", (int)json_len, json_str);
        }
        return;
    }

    if (len >= 12 && memcmp(data, "AUD0", 4) == 0) {
        // 音频数据帧
        // uint32_t seq = __builtin_bswap32(*(uint32_t *)(data + 4));  // 大端，暂时不用
        // uint32_t total = __builtin_bswap32(*(uint32_t *)(data + 8));
        const uint8_t *mp3_payload = data + 12;
        size_t payload_len = len - 12;

        if (payload_len > 0) {
            // 喂给MP3解码器
            mp3_feed(mp3, mp3_payload, payload_len);

            // 解码所有可解码的帧
            int16_t pcm_out[8192];
            size_t total_decoded = 0;
            while (mp3->mp3_len > 0 && total_decoded < sizeof(pcm_out)) {
                size_t samples = mp3_decode_one_frame(mp3);
                if (samples == 0) break;
                size_t copy_len = samples * sizeof(int16_t);
                if (total_decoded + copy_len > sizeof(pcm_out)) {
                    ESP_LOGW(TAG, "PCM输出缓冲区不足，截断");
                    break;
                }
                memcpy((uint8_t *)pcm_out + total_decoded,
                       mp3->pcm_buf, copy_len);
                total_decoded += copy_len;
            }

            if (total_decoded > 0) {
                i2s_spk_write((uint8_t *)pcm_out,
                               total_decoded, pdMS_TO_TICKS(100));
            }
        }
        return;
    }

    // 未知格式
    ESP_LOGW(TAG, "收到未知格式数据包: %d bytes (前4字节: %02X%02X%02X%02X)",
             len, data[0], data[1], data[2], data[3]);
}

// ===== UDP 音频对话 =====
esp_err_t udp_audio_dialog(const uint8_t *pcm_buf, size_t pcm_len)
{
    if (s_is_playing) {
        ESP_LOGW(TAG, "上次对话尚未结束，等待...");
        return ESP_ERR_INVALID_STATE;
    }

    s_is_playing = true;
    s_abort_requested = false;

    // 从 PSRAM 分配 mp3_stream
    mp3_stream_t *mp3 = heap_caps_malloc(sizeof(mp3_stream_t), MALLOC_CAP_SPIRAM);
    if (!mp3) {
        ESP_LOGE(TAG, "MP3 流分配失败！");
        s_is_playing = false;
        return ESP_ERR_NO_MEM;
    }
    mp3_stream_init(mp3);

    // 创建 UDP socket
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_IP);
    if (sock < 0) {
        ESP_LOGE(TAG, "创建 UDP socket 失败: errno=%d", errno);
        free(mp3);
        s_is_playing = false;
        return ESP_FAIL;
    }

    // 设置接收超时
    struct timeval tv = { .tv_sec = 0, .tv_usec = RECV_TIMEOUT * 1000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    // 配置服务器地址
    struct sockaddr_in server_addr = { 0 };
    server_addr.sin_family = AF_INET;
    server_addr.sin_port = htons(UDP_SERVER_PORT);
    inet_pton(AF_INET, UDP_SERVER_IP, &server_addr.sin_addr);

    ESP_LOGI(TAG, "准备发送音频: %d bytes 到 %s:%d",
             pcm_len, UDP_SERVER_IP, SERVER_PORT);
    ESP_LOGI(TAG, "帧大小: %d 字节/帧 (30ms @ 16kHz/16bit/mono)", PCM_CHUNK_SIZE);

    // ===== 发送音频数据（裸PCM，无header）=====
    // 按 960 字节/帧发送，模拟实时流（每帧间隔约30ms）
    size_t offset = 0;
    TickType_t last_tick = xTaskGetTickCount();

    while (offset < pcm_len && !s_abort_requested) {
        size_t chunk = (pcm_len - offset > PCM_CHUNK_SIZE) ?
                        PCM_CHUNK_SIZE : (pcm_len - offset);

        ssize_t sent = sendto(sock, pcm_buf + offset, chunk, 0,
                               (struct sockaddr *)&server_addr,
                               sizeof(server_addr));
        if (sent < 0) {
            ESP_LOGE(TAG, "发送失败: errno=%d, offset=%d", errno, offset);
            break;
        }

        offset += chunk;

        // 模拟实时流速：每发送一帧，延迟约30ms
        // 这样服务器VAD能正确判断语音端点
        vTaskDelay(pdMS_TO_TICKS(30));

        // 每发送 10帧（约300ms）打印一次进度
        if ((offset / PCM_CHUNK_SIZE) % 10 == 0 && offset < pcm_len) {
            ESP_LOGI(TAG, "发送进度: %d/%d bytes (%.1f%%)",
                     offset, pcm_len, 100.0f * offset / pcm_len);
        }

        // 在发送间隙检查是否有服务器回复（非阻塞）
        uint8_t recv_buf[UDP_RECV_BUF];
        struct sockaddr_in from;
        socklen_t from_len = sizeof(from);
        ssize_t n = recvfrom(sock, recv_buf, sizeof(recv_buf),
                              MSG_DONTWAIT,
                              (struct sockaddr *)&from, &from_len);
        if (n > 0) {
            handle_server_packet(recv_buf, n, mp3);
        }
    }

    if (s_abort_requested) {
        ESP_LOGW(TAG, "用户中断发送");
        close(sock);
        free(mp3);
        s_is_playing = false;
        return ESP_OK;
    }

    ESP_LOGI(TAG, "音频发送完成: %d bytes", offset);
    ESP_LOGI(TAG, "等待服务器回复（LLM处理 + TTS合成）...");

    // ===== 接收服务器回复 =====
    // 服务器会发送：
    //   1. llm.stream.start (JSON)
    //   2. llm.delta (JSON，多次）
    //   3. tts.stream.start (JSON)
    //   4. AUD0 + MP3 数据（多次）
    //   5. tts.stream.done (JSON)
    //   6. llm.stream.done (JSON)

    uint8_t recv_buf[UDP_RECV_BUF];
    int no_data_ms = 0;
    int total_mp3 = 0;
    bool got_first_audio = false;

    // 心跳包：全零静音帧，用于保持路由器 NAT 映射活跃
    uint8_t silence_frame[PCM_CHUNK_SIZE];
    memset(silence_frame, 0, sizeof(silence_frame));

    // 接收超时设为 500ms，这样可以在无数据时定期发心跳保持 NAT
    struct timeval tv2 = { .tv_sec = 0, .tv_usec = 500000 };
    setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv2, sizeof(tv2));

    while (!s_abort_requested) {
        struct sockaddr_in from;
        socklen_t from_len = sizeof(from);
        ssize_t n = recvfrom(sock, recv_buf, sizeof(recv_buf), 0,
                             (struct sockaddr *)&from, &from_len);

        if (n < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                no_data_ms += 500;
                // 发送心跳包保持 NAT 映射（每 500ms 一帧静音）
                sendto(sock, silence_frame, sizeof(silence_frame), 0,
                       (struct sockaddr *)&server_addr, sizeof(server_addr));
                if (got_first_audio && no_data_ms > MAX_SILENCE_UDP) {
                    ESP_LOGI(TAG, "接收超时，对话结束");
                    break;
                }
                // 还没收到第一帧音频时，等待更久（LLM处理需要时间）
                if (!got_first_audio && no_data_ms > 30000) {
                    ESP_LOGW(TAG, "等待服务器回复超时（30秒），LLM可能未响应");
                    break;
                }
                continue;
            }
            ESP_LOGE(TAG, "recvfrom 错误: errno=%d", errno);
            break;
        }

        // 收到数据
        no_data_ms = 0;
        handle_server_packet(recv_buf, n, mp3);

        // 检查是否是音频数据
        if (n >= 12 && memcmp(recv_buf, "AUD0", 4) == 0) {
            if (!got_first_audio) {
                got_first_audio = true;
                ESP_LOGI(TAG, "[服务器] 开始接收音频回复");
            }
            total_mp3 += (n - 12);  // 减去头部12字节
        }
    }

    ESP_LOGI(TAG, "对话结束，共接收 %d bytes 音频数据", total_mp3);

    // 播放静音清理
    i2s_spk_flush();

    close(sock);
    free(mp3);

    s_is_playing = false;
    ESP_LOGI(TAG, "UDP 对话会话结束");
    return ESP_OK;
}

bool udp_audio_is_playing(void)
{
    return s_is_playing;
}

void udp_audio_abort(void)
{
    s_abort_requested = true;
    s_is_playing = false;
}
