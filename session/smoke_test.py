"""Stream the real session1 recordings through a local JSON WebSocket mock.

The mock deliberately generates a synthetic tone, not model responses.
This tests transport/artifacts only and never contacts Doubao.
"""
import asyncio
import argparse
import base64
import json
from pathlib import Path
import sys
import time
import uuid

import driver
from websockets.asyncio.server import serve


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tail-s', type=float, default=None,
                        help='末尾继续发送静音的秒数，可用于长时间发送节奏测试')
    args = parser.parse_args()
    config = driver.load_json(driver.ROOT / "session1.json")
    if args.tail_s is not None:
        if args.tail_s < 0:
            raise ValueError('tail-s cannot be negative')
        config['final_tail_s'] = args.tail_s
    config["test_mode"] = True
    clips = driver.prepare(config, driver.ROOT)
    out = driver.ROOT / "outputs" / ("mock_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    server_ws = None

    async def server(ws):
        nonlocal server_ws
        server_ws = ws
        async for message in ws:
            event = json.loads(message)
            if event["type"] == "session.create":
                await ws.send(json.dumps({"type": "session.created", "session": {"id": "local_mock"}}))
            elif event["type"] == "session.close":
                await ws.send(json.dumps({"type": "session.closed"}))
                break

    class SmokeRunner(driver.Runner):
        async def clip(self, item):
            await super().clip(item)
            # Only the local mock is controlled here. Real Runner never generates
            # replies or injects endpoint events; this is a transport fixture.
            import array
            import math
            samples = array.array("h", [int(4000 * math.sin(i * math.tau * 440 / 24000))
                                        for i in range(12000)])
            if sys.byteorder != "little":
                samples.byteswap()
            response_id = "mock_" + item["id"]
            await server_ws.send(json.dumps({"type": "response.output_audio.started", "response_id": response_id}))
            await server_ws.send(json.dumps({"type": "response.output_audio.delta", "response_id": response_id,
                "delta": base64.b64encode(samples.tobytes()).decode()}))
            await server_ws.send(json.dumps({"type": "response.output_audio.done", "response_id": response_id}))

    async with serve(server, "127.0.0.1", 0) as listener:
        port = listener.sockets[0].getsockname()[1]
        config["endpoint"] = f"ws://127.0.0.1:{port}"
        driver.save_json(out / "config.json", config)
        driver.save_json(out / "plan.json", {"clips": [driver.public_clip(c) for c in clips]})
        print(f"LOCAL MOCK ONLY: {out}", flush=True)
        await SmokeRunner(config, clips, out).run(config["endpoint"], "local-test-key")
    print(json.dumps(driver.load_json(out / "summary.json"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
