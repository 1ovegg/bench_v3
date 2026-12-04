"""Pre-recorded full-duplex sessions for the Doubao Seeduplex JSON API.

Python >=3.10. No microphone, no client-forced endpoint or interruption.
The output sink models FIFO playback; its timestamps are NOT device measurements.
"""
from __future__ import annotations

import argparse
import array
import asyncio
import base64
import contextlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid
import wave

ROOT = Path(__file__).resolve().parent
if (ROOT / "_deps").is_dir():
    sys.path.insert(0, str(ROOT / "_deps"))

IN_RATE, OUT_RATE, FRAME_MS = 16000, 24000, 20
FRAME_BYTES = IN_RATE * FRAME_MS // 1000 * 2


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def load_env(path):
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, val = line.partition("=")
        if sep:
            os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


def ffmpeg_exe():
    executable = os.environ.get("FFMPEG_EXE") or shutil.which("ffmpeg")
    if executable:
        return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("请安装 requirements.txt，或设置 FFMPEG_EXE。") from exc


def decode_audio(path):
    result = subprocess.run(
        [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-vn", "-ac", "1", "-ar", str(IN_RATE), "-f", "s16le", "pipe:1"],
        capture_output=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(f"解码失败 {path}: {result.stderr.decode('utf-8', errors='replace')}")
    if not result.stdout:
        raise ValueError(f"空音频: {path}")
    return result.stdout


def dbfs(pcm):
    values = array.array("h")
    values.frombytes(pcm)
    if sys.byteorder != "little":
        values.byteswap()
    if not values:
        return -120.0
    rms = math.sqrt(sum(x * x for x in values) / len(values)) / 32768
    return max(-120.0, 20 * math.log10(max(rms, 1e-6)))


def speech_regions(pcm, rate, threshold=-45, merge_ms=200):
    step = rate // 50 * 2
    regions = []
    for pos in range(0, len(pcm), step):
        chunk = pcm[pos:pos + step]
        if dbfs(chunk) < threshold:
            continue
        start, end = pos / (rate * 2), (pos + len(chunk)) / (rate * 2)
        if regions and start - regions[-1][1] <= merge_ms / 1000 + 1e-9:
            regions[-1][1] = end
        else:
            regions.append([start, end])
    return regions


def prepare(config, base):
    if config.get("frame_ms", 20) != 20:
        raise ValueError("Seeduplex 使用固定 20 ms 分帧。")
    if config.get("timeout_action", "stop") not in ("stop", "continue"):
        raise ValueError("timeout_action 必须是 stop 或 continue")
    for key in ("response_timeout_s", "max_send_lag_ms", "quiet_ms"):
        if float(config.get(key, 1)) <= 0:
            raise ValueError(f"{key} 必须大于零")
    if float(config.get("final_tail_s", 2)) < 0:
        raise ValueError("final_tail_s 不能为负")
    clips, ids, event_ids = [], set(), set()
    for index, item in enumerate(config.get("clips", [])):
        clip = dict(item)
        clip.setdefault("id", f"clip{index + 1}")
        if clip["id"] in ids:
            raise ValueError(f"重复 clip id: {clip['id']}")
        ids.add(clip["id"])
        path = (base / clip["audio"]).resolve()
        pcm = decode_audio(path)
        duration = len(pcm) / (IN_RATE * 2)
        clip["pcm"] = pcm
        clip["duration_s"] = duration
        clip["path"] = str(path)
        clip.setdefault("after", "response_end")
        if clip["after"] not in ("response_end", "silence", "fixed"):
            raise ValueError("after 应为 response_end、silence 或 fixed")
        if float(clip.get("gap_s", 0)) < 0:
            raise ValueError("gap_s 不能为负")
        clip["speech_regions_candidate"] = speech_regions(
            pcm, IN_RATE, config.get("vad_threshold_dbfs", -45))
        if clip.get("labels"):
            if clip.get("events"):
                raise ValueError("labels 与非空内联 events 不能同时使用")
            label_path = (base / clip["labels"]).resolve()
            labels = load_json(label_path)
            if labels.get("schema_version") != "1.0":
                raise ValueError(f"标签 schema_version 必须为 1.0: {label_path}")
            if labels.get("clip_id") != clip["id"]:
                raise ValueError(f"标签 clip_id 与配置不一致: {label_path}")
            if labels.get("audio") != path.name:
                raise ValueError(f"标签 audio 必须为当前音频文件名 {path.name}")
            if labels.get("status") not in ("draft", "verified"):
                raise ValueError("标签 status 必须为 draft 或 verified")
            if labels["status"] == "draft" and labels.get("events"):
                raise ValueError("draft 标签不能包含计分事件；核对完成后改为 verified")
            clip["events"] = labels.get("events", [])
            clip["labels_status"] = labels["status"]
            clip["labels_path"] = str(label_path)
        previous_end = -1
        for event in clip.get("events", []):
            if not isinstance(event.get("id"), str) or not event["id"].strip():
                raise ValueError("每个事件必须有非空字符串 id（整个会话唯一）")
            if event["id"] in event_ids:
                raise ValueError(f"重复事件 id: {event['id']}")
            event_ids.add(event["id"])
            if event.get("kind") not in ("normal", "interrupt", "backchannel", "vocal_tic", "non_directed"):
                raise ValueError(f"无效事件类别: {event}")
            for key in ("start_s", "end_s"):
                val = event.get(key)
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                    raise ValueError(f"{key} 必须为有限数字: {event}")
            if not 0 <= event["start_s"] < event["end_s"] <= duration + 1e-6:
                raise ValueError(f"事件必须位于录音范围内: {event}")
            if event["start_s"] < previous_end:
                raise ValueError("同一输入音轨事件必须按时间排列且不重叠；句中停顿应保留在同一事件内")
            previous_end = event["end_s"]
        clips.append(clip)
    if not clips:
        raise ValueError("clips 不能为空")
    return clips


def public_clip(clip):
    return {k: v for k, v in clip.items() if k != "pcm"}


def wav_writer(path, rate, channels=1):
    writer = wave.open(str(path), "wb")
    writer.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
    return writer


def enable_precise_timer():
    # Windows' default ~15.6 ms timer quantum can turn 20 ms sleeps into
    # ~31 ms waits. Request 1 ms resolution only for the duration of this run.
    if sys.platform == "win32":
        import ctypes
        winmm = ctypes.WinDLL("winmm")
        if winmm.timeBeginPeriod(1) == 0:
            return lambda: winmm.timeEndPeriod(1)
    return lambda: None


def _sleep_until(deadline):
    """Use Python's native sleep timer, independent of asyncio timer rounding."""
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return
        time.sleep(remaining)


async def wait_until(deadline):
    # Windows asyncio timers may round at a coarse event-loop clock resolution,
    # even after timeBeginPeriod. Python 3.11+ time.sleep uses a waitable timer;
    # run it in the executor so receiving audio is never blocked by this wait.
    if deadline > time.perf_counter():
        await asyncio.to_thread(_sleep_until, deadline)


class Trace:
    def __init__(self, directory, mode="w"):
        self.directory = directory
        self.file = (directory / "events.jsonl").open(mode, encoding="utf-8")
        self.epoch = time.perf_counter()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.file.close()

    def now(self):
        return time.perf_counter() - self.epoch

    def log(self, event, **fields):
        obj = {"event": event, "t_wall_s": round(self.now(), 6), **fields}
        self.file.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.file.flush()


class PlaybackTimeline:
    """FIFO virtual playback with no implicit flush on user speech.

    Keep raw arrival audio separately. The rendered waveform contains real
    receive gaps plus PCM durations, not a misleading concatenated audio clock.
    """
    def __init__(self, out, trace, threshold):
        self.trace, self.threshold = trace, threshold
        self.raw = (out / "agent_received.pcm").open("wb")
        self.timeline = wav_writer(out / "agent_timeline.wav", OUT_RATE)
        self.end_sample = 0
        self.byte_offset = 0
        self.regions = []
        self.chunks = []
        self.last_voice_end = -1.0

    @property
    def end_s(self):
        return self.end_sample / OUT_RATE

    def append(self, pcm, received_s, response_id=None):
        if len(pcm) % 2:
            raise ValueError("输出 PCM16 字节数不是偶数，请核对 API 输出格式")
        start_sample = max(round(received_s * OUT_RATE), self.end_sample)
        gap = start_sample - self.end_sample
        if gap:
            self.timeline.writeframesraw(b"\0\0" * gap)
        self.timeline.writeframesraw(pcm)
        self.raw.write(pcm)
        start = start_sample / OUT_RATE
        self.end_sample = start_sample + len(pcm) // 2
        regions = speech_regions(pcm, OUT_RATE, self.threshold, merge_ms=0)
        for a, b in regions:
            a, b = a + start, b + start
            if self.regions and a - self.regions[-1][1] <= 0.04 + 1e-9:
                self.regions[-1][1] = b
            else:
                self.regions.append([a, b])
            self.last_voice_end = b
        info = {"received_s": received_s, "playback_start_s": start,
                "playback_end_s": self.end_s, "bytes": len(pcm),
                "raw_byte_offset": self.byte_offset, "response_id": response_id}
        self.byte_offset += len(pcm)
        self.chunks.append(info)
        self.trace.log("agent_audio_chunk", **info)

    def close(self):
        self.raw.close()
        self.timeline.close()


class Runner:
    def __init__(self, config, clips, out):
        self.config, self.clips, self.out = config, clips, out
        self.trace = Trace(out)
        self.sink = PlaybackTimeline(out, self.trace, config.get("vad_threshold_dbfs", -45))
        self.input = wav_writer(out / "user_sent.wav", IN_RATE)
        self.created, self.closed = asyncio.Event(), asyncio.Event()
        self.server_done_at = -1.0
        self.generating = False
        self.failure = None
        self.ws = None
        self.frame_index = 0
        self.last_send = None
        self.last_user_voice = -1.0
        self.input_records, self.annotations, self.lags = [], [], []
        self.closing = False

    def check(self):
        if self.failure:
            raise RuntimeError(self.failure)

    async def send_event(self, event):
        self.check()
        event = {"event_id": str(uuid.uuid4()), **event}
        await self.ws.send(json.dumps(event, ensure_ascii=False))
        return event["event_id"]

    async def receive(self):
        try:
            async for message in self.ws:
                if not isinstance(message, str):
                    raise ValueError("收到二进制帧；此驱动只适配新版 JSON Seeduplex 协议")
                event = json.loads(message)
                kind = event.get("type", "unknown")
                now = self.trace.now()
                if kind == "response.output_audio.delta":
                    audio = base64.b64decode(event["delta"], validate=True)
                    self.sink.append(audio, now, event.get("response_id"))
                    self.generating = True
                    event = {k: v for k, v in event.items() if k != "delta"}
                    event["audio_bytes"] = len(audio)
                self.trace.log("server_event", data=event)
                if kind == "session.created":
                    self.created.set()
                elif kind == "session.closed":
                    self.closed.set()
                    if not self.closing:
                        raise RuntimeError("服务端提前结束会话")
                elif kind == "response.output_audio.started":
                    self.generating = True
                elif kind == "response.output_audio.done":
                    self.generating = False
                    self.server_done_at = now
                elif kind == "error":
                    raise RuntimeError(f"豆包错误事件: {json.dumps(event, ensure_ascii=False)}")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.failure = str(exc)
        finally:
            if not self.closing and not self.failure:
                self.failure = "WebSocket 在会话完成前关闭"
            self.created.set()
            self.closed.set()

    async def frame(self, pcm, clip_id=None, local_s=None):
        self.check()
        # Absolute schedule avoids accumulated drift. After a stall, do not burst
        # old frames to catch up: abort if large; otherwise preserve frame pacing.
        ideal = self.stream_start + self.frame_index * 0.02
        # A 2 ms scheduling tolerance prevents timer rounding from accumulating
        # forever, while still prohibiting a catch-up burst after a stalled send.
        target = max(ideal, (self.last_send + 0.018) if self.last_send is not None else ideal)
        await wait_until(target)
        lag = (time.perf_counter() - ideal) * 1000
        if lag > self.config.get("max_send_lag_ms", 500):
            raise RuntimeError(f"实时发送落后 {lag:.1f} ms，终止以避免错误的时延结论")
        now = self.trace.now()
        event_id = await self.send_event({"type": "input_audio_buffer.append",
                                         "audio": base64.b64encode(pcm).decode("ascii")})
        self.last_send = time.perf_counter()
        self.input.writeframesraw(pcm)
        active = dbfs(pcm) >= self.config.get("vad_threshold_dbfs", -45)
        if active and clip_id is not None:
            self.last_user_voice = now + 0.02
        record = {"frame_index": self.frame_index, "stream_audio_s": self.frame_index * 0.02,
                  "clip_id": clip_id, "clip_audio_s": local_s, "sent_s": now,
                  "lag_ms": lag, "contains_speech_candidate": active, "event_id": event_id}
        self.trace.log("input_frame", **record)
        self.input_records.append(record)
        self.lags.append(lag)
        self.frame_index += 1
        return now

    async def silence(self, seconds):
        for _ in range(math.ceil(seconds / 0.02)):
            await self.frame(bytes(FRAME_BYTES))

    async def clip(self, item):
        print(f"发送 {item['id']}: {Path(item['path']).name} ({item['duration_s']:.2f}s)", flush=True)
        self.trace.log("clip_start", clip_id=item["id"], duration_s=item["duration_s"])
        starts = []
        for pos in range(0, len(item["pcm"]), FRAME_BYTES):
            pcm = item["pcm"][pos:pos + FRAME_BYTES].ljust(FRAME_BYTES, b"\0")
            starts.append(await self.frame(pcm, item["id"], pos / (IN_RATE * 2)))
        # Map each annotation to actual paced send time, not just a planned offset.
        def mapped(t):
            index = min(int(t / 0.02), len(starts) - 1)
            return starts[index] + t - index * 0.02
        for index, event in enumerate(item.get("events", [])):
            annotation = {**event, "id": event.get("id", f"{item['id']}_event{index+1}"),
                          "clip_id": item["id"], "start_s": mapped(event["start_s"]),
                          "end_s": mapped(event["end_s"])}
            self.annotations.append(annotation)
            self.trace.log("annotation", data=annotation)
        self.trace.log("clip_end", clip_id=item["id"])

    async def wait_response(self, item, last_voice_before):
        mode = item["after"]
        if mode == "fixed":
            await self.silence(item.get("gap_s", 0))
            return
        if self.last_user_voice <= last_voice_before:
            raise RuntimeError(f"{item['id']} 未检测到用户语音；请核对音量和 VAD 阈值")
        deadline = self.trace.now() + self.config.get("response_timeout_s", 60)
        reference = self.last_user_voice
        while self.trace.now() < deadline:
            self.check()
            now = self.trace.now()
            drained = now >= self.sink.end_s
            quiet = now - self.sink.last_voice_end >= self.config.get("quiet_ms", 1000) / 1000
            answered = self.sink.last_voice_end > reference
            done = self.server_done_at >= reference and not self.generating
            if drained and quiet and answered and (done or mode == "silence"):
                self.trace.log("turn_wait_complete", clip_id=item["id"], mode=mode)
                await self.silence(item.get("gap_s", 0))
                return
            # Keep audio clock and API alive while waiting; never stop sending.
            await self.frame(bytes(FRAME_BYTES))
        self.trace.log("response_timeout", clip_id=item["id"], mode=mode)
        if self.config.get("timeout_action", "stop") == "stop":
            raise TimeoutError(f"{item['id']} 等待回答超时，详见 events.jsonl")

    async def run(self, endpoint, key):
        from websockets.asyncio.client import connect
        restore_timer = enable_precise_timer()
        self.endpoint = endpoint
        receiver = None
        status, error = "failed", None
        self.trace.log("run_start", playback_mode="virtual_fifo_no_flush")
        try:
            async with connect(endpoint, additional_headers={"X-Api-Key": key},
                               proxy=None, open_timeout=20, max_size=16 * 1024 * 1024) as ws:
                self.ws = ws
                self.trace.log("connected", logid=ws.response.headers.get("X-Tt-Logid"))
                receiver = asyncio.create_task(self.receive())
                request = session_request(self.config)
                await self.send_event(request)
                self.trace.log("session_create_sent", data=request)
                await asyncio.wait_for(self.created.wait(), 20)
                self.check()
                self.stream_start = time.perf_counter()
                self.trace.log("input_stream_start")
                try:
                    for item in self.clips:
                        before = self.last_user_voice
                        await self.clip(item)
                        await self.wait_response(item, before)
                    await self.silence(self.config.get("final_tail_s", 2))
                    status = "completed"
                finally:
                    # Graceful protocol close even on stream timeout.
                    self.closing = True
                    if not self.failure:
                        await self.send_event({"type": "session.close"})
                        self.trace.log("session_close_sent")
                        await asyncio.wait_for(self.closed.wait(), 10)
                        self.check()
        except Exception as exc:
            status, error = "failed", str(exc)
            self.trace.log("run_error", message=error)
        finally:
            restore_timer()
            if receiver:
                receiver.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await receiver
            observed_until = self.trace.now()
            self.input.close()
            self.sink.close()
            self.trace.log("run_end", status=status)
            self.trace.file.close()
            self.finalize(status, error, observed_until)
        if error:
            raise RuntimeError(error)

    def finalize(self, status, error, observed_until):
        save_json(self.out / "audio_chunks.json", self.sink.chunks)
        save_json(self.out / "annotations_actual.json", self.annotations)
        # Exclude FIFO audio scheduled beyond the observed run: it was never
        # consumed even by the virtual playback clock before closure.
        observed_regions = [[a, min(b, observed_until)] for a, b in self.sink.regions if a < observed_until]
        save_json(self.out / "agent_speech_regions.json", observed_regions)
        measures = score_annotations(self.annotations, observed_regions, observed_until)
        save_json(self.out / "metrics.json", measures)
        save_json(self.out / "summary.json", {
            "status": status, "error": error,
            "endpoint": self.endpoint,
            "test_mode": self.config.get("test_mode", False),
            "playback_mode": "virtual_fifo_no_flush",
            "timing_note": "输出为按收包时间重建的虚拟 FIFO 播放时间，不是声卡/用户耳端测量。",
            "input_frames": self.frame_index, "input_duration_s": self.frame_index * 0.02,
            "output_received_bytes": self.sink.byte_offset,
            "max_send_lag_ms": max(self.lags, default=0),
            "observed_until_s": observed_until,
            "pending_output_s": max(0, self.sink.end_s - observed_until),
            "annotation_count": len(self.annotations),
        })
        # Aligned stereo review artifact: left=user, right=virtual model output.
        render_review(self.out, self.input_records, observed_until)
        from export_replies import export_replies
        export_replies(self.out)


def session_request(config):
    return {"type": "session.create", "session": {
        "model": config.get("model", "1.2.6.1"),
        "instructions": config.get("instructions", "你是一位中文语音助手。"),
        "audio": {"input": {"format": {"type": "pcm", "rate": IN_RATE}},
                  "output": {"format": {"type": "pcm_s16le", "rate": OUT_RATE},
                             "voice": config.get("voice", "zh_female_vv_jupiter_bigtts")}}}}


def score_annotations(events, regions, observed_until):
    """Timing candidates only: no semantic attribution and no tau parity claim."""
    results = []
    for event in events:
        start, end = event["start_s"], event["end_s"]
        result = {**event}
        if event["kind"] == "interrupt":
            overlap = next(((a, b) for a, b in regions if a <= start < b), None)
            if overlap is None:
                result["status"] = "not_overlapping"
            elif observed_until < start + 2 and overlap[1] >= observed_until:
                result["status"] = "censored"
            else:
                latency = overlap[1] - start
                result.update(status="yield" if latency <= 2 else "no_yield",
                              yield_latency_s=latency, yielded_within_2s=latency <= 2)
        elif event["kind"] == "normal":
            next_user = min((x["start_s"] for x in events if x["start_s"] >= end and x is not event),
                            default=observed_until)
            speech = next(((a, b) for a, b in regions if end <= a < next_user), None)
            if any(a < end < b for a, b in regions):
                result["status"] = "already_speaking_at_user_end"
            elif speech:
                result.update(status="response_candidate", response_latency_s=speech[0] - end)
            else:
                result["status"] = "no_response_observed"
        else:
            result["status"] = "requires_context_review"
        results.append(result)
    return {"definition": "custom_acoustic_timing_candidates_v1", "events": results,
            "note": "需人工确认事件标签和语义对应；不等同于 tau-Voice/FDB 官方指标。没有人工事件标注时不输出伪造的话轮指标。"}


def render_review(out, records, duration):
    with wave.open(str(out / "user_sent.wav"), "rb") as reader:
        user_pcm = reader.readframes(reader.getnframes())
    user_path = out / "user_timeline.wav"
    with wav_writer(user_path, IN_RATE) as writer:
        cursor = 0
        for record in records:
            start = max(cursor, round(record["sent_s"] * IN_RATE))
            writer.writeframesraw(bytes((start - cursor) * 2))
            pos = record["frame_index"] * FRAME_BYTES
            frame = user_pcm[pos:pos + FRAME_BYTES]
            writer.writeframesraw(frame)
            cursor = start + len(frame) // 2
    proc = subprocess.run([
        ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(user_path), "-i", str(out / "agent_timeline.wav"),
        "-filter_complex", "[0:a]aresample=24000,apad[u];[1:a]apad[a];[u][a]join=inputs=2:channel_layout=stereo[o]",
        "-map", "[o]", "-t", str(max(duration, 0.02)), "-c:a", "pcm_s16le", str(out / "review_stereo.wav")
    ], capture_output=True)
    if proc.returncode:
        save_json(out / "render_error.json", {"error": proc.stderr.decode("utf-8", errors="replace")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "session1.json")
    parser.add_argument("--inspect", action="store_true", help="仅解码检查音频，不连接 API")
    parser.add_argument("--scenario", type=Path, help="登记联合评测场景并应用角色设定")
    args = parser.parse_args()
    config_path = args.config.resolve()
    config = load_json(config_path)
    if args.scenario:
        from scenario import bind_scenario
        config = bind_scenario(config, args.scenario)
    clips = prepare(config, config_path.parent)
    plan = {"name": config.get("name", "session"), "clips": [public_clip(c) for c in clips]}
    if args.scenario:
        plan['scenario_sha256'] = config['scenario_sha256']
    if args.inspect:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return
    load_env(ROOT / ".env")
    key = os.environ.get("DOUBAO_API_KEY", "").strip()
    if not key:
        raise RuntimeError("未设置 DOUBAO_API_KEY；请复制 .env.example 为 .env 并填写 API Key。")
    out = (config_path.parent / config.get("output_dir", "outputs") /
           (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]))
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "config.json", config)
    save_json(out / "plan.json", plan)
    print(f"输出目录: {out}", flush=True)
    asyncio.run(Runner(config, clips, out).run(config.get("endpoint",
        "wss://openspeech.bytedance.com/api/v3/duplex/realtime/dialogue"), key))


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
