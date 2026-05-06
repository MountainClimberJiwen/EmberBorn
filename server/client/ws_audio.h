// main/ws_audio.h
// WebSocket 音频发送与接收模块
// 负责：PCM音频 → WebSocket发送 → 接收MP3 → 解码 → I2S播放

#ifndef WS_AUDIO_H
#define WS_AUDIO_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

// ===== 服务器配置 =====
#define WS_SERVER_URL  "ws://150.158.27.27:8011/ws/udp-mic"
#define WS_UDP_HOST    "127.0.0.1"   // 服务端发回UDP的目标地址（对本机无意义，填任意IP）
#define WS_UDP_PORT     10086
#define WS_FRAME_MS     30            // 每帧毫秒数
#define WS_SPEED        1.0
#define WS_TAIL_SILENCE 1800          // 尾部静音毫秒
#define WS_LISTEN_SEC   180           // 最大监听时长
#define WS_IDLE_TIMEOUT 20            // 空闲超时

// ===== 对话会话 =====
/**
 * @brief 开始一次语音对话
 *
 * 流程：
 * 1. 连接 WebSocket
 * 2. 将 pcm_buf 中的 PCM 音频 base64 编码后发送
 * 3. 接收 AI 回复音频流，边解码边通过 i2s_spk 播放
 * 4. 对话结束后自动关闭连接
 *
 * @param pcm_buf   PCM 音频数据（16bit 有符号，单声道，16kHz）
 * @param pcm_len   PCM 数据字节数
 * @return ESP_OK=成功，其他=失败
 */
esp_err_t ws_audio_dialog(const uint8_t *pcm_buf, size_t pcm_len);

/**
 * @brief 当前是否正在对话（播放中）
 */
bool ws_audio_is_playing(void);

/**
 * @brief 中断当前播放（可选）
 */
void ws_audio_abort(void);

#endif // WS_AUDIO_H
