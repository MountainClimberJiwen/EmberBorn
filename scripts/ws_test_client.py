import argparse
import asyncio
import base64
from pathlib import Path

import websockets


async def run_client(
    url: str,
    text: str | None,
    prompt: str | None,
    output: Path,
    tau: float,
    speed: float,
    reference: str | None,
    ollama_host: str,
    model: str,
    session_id: str | None,
    reset_session: bool,
    voice_use_ollama: bool,
):
    output.parent.mkdir(parents=True, exist_ok=True)
    async with websockets.connect(
        url,
        max_size=20 * 1024 * 1024,
        ping_interval=None,
        ping_timeout=None,
    ) as ws:
        payload = {
            'text': text or '',
            'prompt': prompt or '',
            'tau': tau,
            'speed': speed,
            'chunk_chars': 4,
            'delay_ms': 70,
            'ollama_host': ollama_host,
            'model': model,
            'session_id': session_id or '',
            'reset_session': reset_session,
            'voice_use_ollama': voice_use_ollama,
        }
        if reference:
            payload['reference'] = reference

        await ws.send(__import__('json').dumps(payload))

        with output.open('wb') as f:
            while True:
                msg = await ws.recv()
                data = __import__('json').loads(msg)
                t = data.get('type')
                if t == 'text.delta':
                    print(data['text'], end='', flush=True)
                elif t == 'audio.chunk':
                    f.write(base64.b64decode(data['data']))
                    f.flush()
                elif t in ('model.loading', 'model.ready', 'stt.start', 'stt.partial', 'stt.result', 'start'):
                    print(f"\n[{t}] {data}")
                elif t == 'error':
                    raise RuntimeError(data.get('message', 'unknown server error'))
                elif t == 'done':
                    print('\n\n[done]', data)
                    break


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='ws://127.0.0.1:8010/clone/ws')
    parser.add_argument('--text', default=None)
    parser.add_argument('--prompt', default='')
    parser.add_argument('--output', default='output/demo_ws_stream.mp3')
    parser.add_argument('--tau', type=float, default=0.15)
    parser.add_argument('--speed', type=float, default=0.96)
    parser.add_argument('--reference', default=None)
    parser.add_argument('--ollama-host', default='http://127.0.0.1:11434')
    parser.add_argument('--model', default='qwen3-vl:8b')
    parser.add_argument('--session-id', default=None)
    parser.add_argument('--reset-session', action='store_true')
    parser.add_argument('--no-voice-use-ollama', action='store_true')
    args = parser.parse_args()

    if not args.text and not args.prompt:
        raise SystemExit('either --text or --prompt is required')

    asyncio.run(
        run_client(
            args.url,
            args.text,
            args.prompt,
            Path(args.output),
            args.tau,
            args.speed,
            args.reference,
            args.ollama_host,
            args.model,
            args.session_id,
            args.reset_session,
            not args.no_voice_use_ollama,
        )
    )
