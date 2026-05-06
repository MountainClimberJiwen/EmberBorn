import socket
import pyaudio

# 改成服务端IP，本机测试用 127.0.0.1
UDP_IP = "127.0.0.1"
UDP_PORT = 5005

CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 44100

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

p = pyaudio.PyAudio()
stream = p.open(
    format=FORMAT,
    channels=CHANNELS,
    rate=RATE,
    input=True,
    frames_per_buffer=CHUNK
)

print("客户端已启动，正在发送音频...")

while True:
    try:
        data = stream.read(CHUNK)
        sock.sendto(data, (UDP_IP, UDP_PORT))
    except OSError:
        # 溢出直接跳过，不影响出声
        continue