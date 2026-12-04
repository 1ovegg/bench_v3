"""Offline per-response WAV export from existing or new driver run artifacts."""
import argparse
import json
from pathlib import Path
import wave

RATE = 24000


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def export_replies(run_dir):
    run_dir = Path(run_dir).resolve()
    chunks = load(run_dir / "audio_chunks.json")
    summary = load(run_dir / "summary.json")
    observed_until = summary["observed_until_s"]
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    # Index server lifecycle/transcript evidence by response ID. When the server
    # omits IDs on audio chunks, use logged lifecycle boundaries, never VAD pauses.
    groups, order = {}, []

    def group(key, response_id=None):
        if key not in groups:
            groups[key] = {"response_id": response_id, "chunks": [], "text_parts": [],
                           "audio_done_received": False, "canceled": False}
            order.append(key)
        return groups[key]

    lifecycle, active, anonymous = [], None, 0
    for event in events:
        if event.get("event") != "server_event":
            continue
        data = event["data"]
        kind = data.get("type")
        rid = data.get("response_id") or data.get("response", {}).get("id")
        if kind == "response.output_audio.started":
            if rid:
                active = "id:" + str(rid)
            else:
                anonymous += 1
                active = f"anonymous:{anonymous}"
            group(active, rid)
            lifecycle.append((event["t_wall_s"], "start", active))
        key = "id:" + str(rid) if rid else active
        if key and kind in ("response.output_text.delta", "response.output_text.done",
                            "response.output_audio.done", "response.canceled"):
            entry = group(key, rid)
            if data.get("question_id"):
                entry["question_id"] = data["question_id"]
            if kind == "response.output_text.delta":
                entry["text_parts"].append(data.get("delta", ""))
            elif kind == "response.output_text.done" and data.get("text"):
                entry["final_text"] = data["text"]
            elif kind == "response.output_audio.done":
                entry["audio_done_received"] = True
                lifecycle.append((event["t_wall_s"], "end", key))
                if key == active:
                    active = None
            elif kind == "response.canceled":
                entry["canceled"] = True

    # Lifecycle entries and received timestamps share the run's monotonic clock.
    for index, chunk in enumerate(chunks):
        rid = chunk.get("response_id")
        if rid:
            key = "id:" + str(rid)
        else:
            key = None
            for timestamp, action, candidate in lifecycle:
                # chunk receipt precedes the associated server_event log by a
                # fraction of a millisecond; starts are separate earlier events.
                if timestamp > chunk["received_s"]:
                    break
                if action == "start":
                    key = candidate
                elif candidate == key:
                    key = None
            if key is None:
                # Ambiguous chunks stay separate and explicitly unassigned.
                key = f"unassigned:{index}"
        group(key, rid)["chunks"].append(chunk)

    order = sorted((key for key in order if groups[key]["chunks"]),
                   key=lambda key: groups[key]["chunks"][0]["received_s"])
    destination = run_dir / "replies"
    destination.mkdir(exist_ok=True)
    rows = []
    clip_starts = [x for x in events if x.get("event") == "clip_start"]
    with (run_dir / "agent_received.pcm").open("rb") as source:
        for number, key in enumerate(order, 1):
            entry = groups[key]
            received, observed, parts = bytearray(), bytearray(), []
            for chunk in entry["chunks"]:
                source.seek(chunk["raw_byte_offset"])
                pcm = source.read(chunk["bytes"])
                if len(pcm) != chunk["bytes"]:
                    raise ValueError("原始 PCM 长度与 chunk 索引不一致")
                received.extend(pcm)
                played_samples = min(len(pcm) // 2, max(0, int((observed_until - chunk["playback_start_s"]) * RATE + 1e-6)))
                observed.extend(pcm[:played_samples * 2])
                parts.append({**chunk, "observed_samples": played_samples})
            stem = f"reply_{number:04d}"
            write_wav(destination / f"{stem}.wav", received)
            write_wav(destination / f"{stem}_observed.wav", observed)
            first = entry["chunks"][0]
            candidate = next((x["clip_id"] for x in reversed(clip_starts)
                              if x["t_wall_s"] <= first["received_s"]), None)
            row = {"reply_id": stem, "response_id": entry["response_id"],
                   "question_id": entry.get("question_id"),
                   "grouping": "response_id" if key.startswith("id:") else ("audio_lifecycle" if key.startswith("anonymous:") else "unassigned_chunk"),
                   "source_clip_candidate": candidate,
                   "association_note": "最近启动的输入文件，仅时间关联；不代表已确认回应某条用户意图。",
                   "audio": f"replies/{stem}.wav", "observed_audio": f"replies/{stem}_observed.wav",
                   "sample_rate": RATE, "channels": 1, "sample_width_bytes": 2,
                   "received_duration_s": len(received) / (RATE * 2),
                   "observed_duration_s": len(observed) / (RATE * 2),
                   "first_received_s": first["received_s"],
                   "playback_start_s": first["playback_start_s"],
                   "playback_end_s": entry["chunks"][-1]["playback_end_s"],
                   "audio_done_received": entry["audio_done_received"],
                   "canceled": entry["canceled"],
                   "has_unobserved_audio": len(received) > len(observed),
                   "text": entry.get("final_text") or "".join(entry["text_parts"]),
                   "chunks": parts}
            (destination / f"{stem}.json").write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
            rows.append({k: v for k, v in row.items() if k != "chunks"})
    index = {"schema_version": "1.0", "test_mode": summary.get("test_mode", False),
             "run_status": summary.get("status"), "playback_mode": summary.get("playback_mode"),
             "note": "reply WAV 按响应拼接原始 PCM，保留原有静音但不插入网络等待；observed WAV 仅包含观察结束前虚拟播放消费的各块样本。整场实际间隙见 agent_timeline.wav。",
             "replies": rows}
    (destination / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    result = export_replies(args.run_dir)
    print(f"Exported {len(result['replies'])} replies to {args.run_dir / 'replies'}")
