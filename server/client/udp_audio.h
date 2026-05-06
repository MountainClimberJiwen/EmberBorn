// main/udp_audio.h
// UDP 音频发送与接收模块
// 负责：PCM音频 → UDP发送 → 接收MP3 → 解码 → I2S播放

#ifndef UDP_AUDIO_H
#define UDP_AUDIO_H

#include <stdint.h>
#include <stdbool.h>
#include "esp_err.h"

// ===== 服务器配置 =====
#define UDP_SERVER_IP   "150.158.27.27"
// 服务器端口：10086（见 udp_server.py 第97行）
#define UDP_SERVER_PORT  10086

// 音频参数（与服务器协商）
#define UDP_AUDIO_SR     16000  // 采样率
#define UDP_AUDIO_BITS   16     // 位深度
#define UDP_AUDIO_CH     1      // 通道数
#define PCM_CHUNK_SIZE   960     // 每帧960字节 (30ms @ 16kHz/16bit/mono)

// ===== 对话会话 =====
/**
 * @brief 开始一次语音对话（UDP版本）
 *
 * 流程：
 * 1. 创建 UDP socket
 * 2. 将 pcm_buf 中的 PCM 音频通过 UDP 发送
 * 3. 接收服务器返回的 MP3 数据
 * 4. 边接收边解码边通过 i2s_spk 播放
 * 5. 对话结束后关闭 socket
 *
 * @param pcm_buf   PCM 音频数据（16bit 有符号，单声道，16kHz）
 * @param pcm_len   PCM 数据字节数
 * @return ESP_OK=成功，其他=失败
 */
esp_err_t udp_audio_dialog(const uint8_t *pcm_buf, size_t pcm_len);

/**
 * @brief 当前是否正在对话（播放中）
 */
bool udp_audio_is_playing(void);

/**
 * @brief 中断当前播放（可选）
 */
void udp_audio_abort(void);

#endif // UDP_AUDIO_H
