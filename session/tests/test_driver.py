import array
import asyncio
import base64
import contextlib
import json
from pathlib import Path
import tempfile
import time
import unittest
import wave
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import driver
from websockets.asyncio.server import serve


def tone(seconds=0.1, rate=16000):
    import math
    values = array.array('h', [int(5000 * math.sin(i * 2 * math.pi * 440 / rate))
                               for i in range(round(seconds * rate))])
    if sys.byteorder != 'little':
        values.byteswap()
    return values.tobytes()


class AudioTests(unittest.TestCase):
    def test_timeline_preserves_network_gaps_and_fifo(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            trace = driver.Trace(out)
            sink = driver.PlaybackTimeline(out, trace, -45)
            sink.append(tone(.1, 24000), 1.0, 'r1')
            sink.append(tone(.1, 24000), 1.05, 'r1')
            sink.append(tone(.1, 24000), 2.0, 'r2')
            sink.close()
            trace.file.close()
            self.assertEqual([round(c['playback_start_s'], 2) for c in sink.chunks], [1, 1.1, 2])
            with wave.open(str(out / 'agent_timeline.wav'), 'rb') as reader:
                self.assertAlmostEqual(reader.getnframes() / 24000, 2.1)

    def test_invalid_interruption_is_not_success(self):
        events = [{'id': 'x', 'kind': 'interrupt', 'start_s': 9, 'end_s': 11}]
        metrics = driver.score_annotations(events, [[3.5, 8]], 15)
        self.assertEqual(metrics['events'][0]['status'], 'not_overlapping')
        self.assertNotIn('yield_latency_s', metrics['events'][0])

    def test_interruption_yield_and_censoring(self):
        events = [{'kind': 'interrupt', 'start_s': 9, 'end_s': 11}]
        self.assertAlmostEqual(driver.score_annotations(events, [[4, 9.6]], 15)
                               ['events'][0]['yield_latency_s'], .6)
        self.assertEqual(driver.score_annotations(events, [[4, 10]], 10)
                         ['events'][0]['status'], 'censored')

    def test_pcm_decoding_preserves_embedded_silence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'embedded.wav'
            pcm = tone(.1) + bytes(16000 * 2) + tone(.1)
            with driver.wav_writer(path, 16000) as writer:
                writer.writeframes(pcm)
            decoded = driver.decode_audio(path)
            self.assertEqual(decoded, pcm)
            regions = driver.speech_regions(decoded, 16000)
            self.assertEqual(len(regions), 2)
            self.assertAlmostEqual(regions[1][0], 1.1)


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_pacing_with_coarse_event_loop_clock(self):
        # Reproduce the Windows timer-granularity condition independently of
        # API/network behavior; deadlines must stay paced without 31 ms sleeps.
        loop = asyncio.get_running_loop()
        old_resolution = loop._clock_resolution
        loop._clock_resolution = .015625
        times = []
        start = time.perf_counter()
        try:
            for i in range(1, 61):
                await driver.wait_until(start + i * .02)
                times.append(time.perf_counter())
        finally:
            loop._clock_resolution = old_resolution
        self.assertLess(times[-1] - (start + 1.2), .15)
        self.assertLess(sum(b-a > .03 for a, b in zip(times, times[1:])), 5)

    async def test_one_connection_multiple_clips_with_continuous_silence(self):
        """Mock actual JSON websocket protocol, audio pacing and retained session."""
        received, connections, frame_times = [], [], []
        jobs = []
        loop = asyncio.get_running_loop()

        async def server(ws):
            connections.append(1)
            self.assertEqual(ws.request.headers['X-Api-Key'], 'test-key')
            voice_run = False
            silence_count = 0

            async def answer():
                await ws.send(json.dumps({'type': 'response.output_audio.started'}))
                await ws.send(json.dumps({'type': 'response.output_audio.delta', 'response_id': 'r',
                    'delta': base64.b64encode(tone(.06, 24000)).decode()}))
                await ws.send(json.dumps({'type': 'response.output_audio.done'}))

            async for raw in ws:
                event = json.loads(raw)
                received.append(event)
                if event['type'] == 'session.create':
                    self.assertEqual(event['session']['audio']['output']['format']['type'], 'pcm_s16le')
                    await ws.send(json.dumps({'type': 'session.created', 'session': {'id': 'mock'}}))
                elif event['type'] == 'input_audio_buffer.append':
                    frame_times.append(loop.time())
                    pcm = base64.b64decode(event['audio'])
                    self.assertEqual(len(pcm), 640)
                    if driver.dbfs(pcm) > -45:
                        voice_run, silence_count = True, 0
                    elif voice_run:
                        silence_count += 1
                        if silence_count >= 2:
                            voice_run = False
                            jobs.append(asyncio.create_task(answer()))
                elif event['type'] == 'session.close':
                    await ws.send(json.dumps({'type': 'session.closed'}))
                    break

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            config = {'quiet_ms': 40, 'response_timeout_s': 3, 'max_send_lag_ms': 1000,
                      'final_tail_s': .04}
            pcm = tone(.1)
            clips = [dict(id=f'c{i}', path='mock.wav', pcm=pcm, duration_s=.1,
                          after='response_end', events=[]) for i in (1, 2)]
            async with serve(server, '127.0.0.1', 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                await driver.Runner(config, clips, out).run(f'ws://127.0.0.1:{port}', 'test-key')
            await asyncio.gather(*jobs)
            self.assertEqual(len(connections), 1)
            types = [x['type'] for x in received]
            self.assertEqual(types.count('session.create'), 1)
            self.assertEqual(types.count('session.close'), 1)
            self.assertNotIn('response.cancel', types)
            self.assertNotIn('input_audio_buffer.commit', types)
            self.assertEqual(driver.load_json(out / 'summary.json')['status'], 'completed')
            self.assertTrue((out / 'review_stereo.wav').exists())
            events = [json.loads(x) for x in (out / 'events.jsonl').read_text(encoding='utf-8').splitlines()]
            sent = [x['sent_s'] for x in events if x['event'] == 'input_frame']
            # Network receive callbacks may batch frames. Assert actual client
            # send pacing, rather than equating network delivery to send time.
            self.assertTrue(all(b-a >= .017 for a, b in zip(sent, sent[1:])))
            self.assertEqual(sum(x['event'] == 'turn_wait_complete' for x in events), 2)

    async def test_error_event_propagates_and_artifacts_survive(self):
        async def server(ws):
            await ws.recv()
            await ws.send(json.dumps({'type': 'error', 'error': {'message': 'bad config'}}))
            with contextlib.suppress(Exception):
                await ws.wait_closed()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            async with serve(server, '127.0.0.1', 0) as listener:
                port = listener.sockets[0].getsockname()[1]
                with self.assertRaisesRegex(RuntimeError, 'bad config'):
                    await driver.Runner({}, [], out).run(f'ws://127.0.0.1:{port}', 'test-key')
            self.assertEqual(driver.load_json(out / 'summary.json')['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
