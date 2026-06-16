import asyncio
import json
import os
import re
import subprocess
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

async def generate_tts(text, output_path, voice="zh-CN-XiaoxiaoNeural"):
    try:
        import edge_tts
        communicate = edge_tts.Communicate(text, voice)
        await communicate.save(output_path)
        return True
    except Exception as e:
        print(f"  [TTS] Failed: {e}")
        return False

def seconds_to_srt(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds - int(seconds)) * 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

async def process_video(video_path, scenes, output_path, fps=24, bgm_path=None):
    scene_clips = scenes
    audio_dir = os.path.join(PROJECT_ROOT, "output", "_audio")
    os.makedirs(audio_dir, exist_ok=True)

    subtitle_lines = []
    tts_clips = []
    current_time = 0.0

    for i, scene in enumerate(scene_clips):
        prompt = scene.get("prompt", "")
        prompt_clean = re.sub(r',\s*high quality,.*$', '', prompt)
        prompt_clean = re.sub(r'\s+', ' ', prompt_clean).strip()

        vlen = scene.get("video_length", 49)
        duration = vlen / fps

        subtitle_lines.append((current_time, current_time + duration, prompt_clean))

        tts_path = os.path.join(audio_dir, f"scene_{i+1:03d}.mp3")
        success = await generate_tts(prompt_clean, tts_path)
        if success:
            tts_clips.append(tts_path)
        current_time += duration

    srt_path = os.path.join(audio_dir, "subtitles.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        for idx, (start, end, text) in enumerate(subtitle_lines, 1):
            f.write(f"{idx}\n")
            f.write(f"{seconds_to_srt(start)} --> {seconds_to_srt(end)}\n")
            f.write(f"{text}\n\n")

    print(f"[PostProcess] SRT saved: {srt_path}")

    video_with_subs = os.path.join(audio_dir, "video_with_subs.mp4")
    srt_escaped = srt_path.replace(":", "\\:").replace("'", "\\\\'")
    result = subprocess.run([
        "ffmpeg", "-y", "-i", video_path,
        "-vf", f"subtitles='{srt_escaped}':force_style='FontSize=16,FontName=Noto+Sans+SC,PrimaryColour=&H00FFFFFF,OutlineColour=&H40000000,BorderStyle=1,Alignment=2'",
        "-c:a", "copy", video_with_subs
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[PostProcess] Subtitle burn failed, using original video")
        video_with_subs = video_path
    else:
        print(f"[PostProcess] Subtitles burned: {video_with_subs}")

    if tts_clips:
        tts_concat = os.path.join(audio_dir, "tts_concat.txt")
        with open(tts_concat, "w") as f:
            for p in tts_clips:
                f.write(f"file '{os.path.abspath(p)}'\n")
        tts_mixed = os.path.join(audio_dir, "tts_combined.mp3")
        subprocess.run([
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", tts_concat, "-c", "copy", tts_mixed
        ], check=True, capture_output=True)

        if bgm_path and os.path.exists(bgm_path):
            bgm_loop = os.path.join(audio_dir, "bgm_loop.mp3")
            probe = subprocess.run([
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", video_with_subs
            ], capture_output=True, text=True)
            video_dur = float(probe.stdout.strip())
            subprocess.run([
                "ffmpeg", "-y", "-stream_loop", "-1", "-i", bgm_path,
                "-t", str(video_dur), "-c", "copy", bgm_loop
            ], check=True, capture_output=True)

            bgm_lowered = os.path.join(audio_dir, "bgm_lowered.mp3")
            subprocess.run([
                "ffmpeg", "-y", "-i", bgm_loop, "-af", "volume=0.15",
                bgm_lowered
            ], check=True, capture_output=True)

            audio_mixed = os.path.join(audio_dir, "audio_mixed.mp3")
            subprocess.run([
                "ffmpeg", "-y", "-i", tts_mixed, "-i", bgm_lowered,
                "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=first[out]",
                "-map", "[out]", audio_mixed
            ], check=True, capture_output=True)
            final_audio = audio_mixed
        else:
            final_audio = tts_mixed

        final_output = output_path if output_path.endswith(".mp4") else output_path + ".mp4"
        subprocess.run([
            "ffmpeg", "-y", "-i", video_with_subs, "-i", final_audio,
            "-c:v", "copy", "-c:a", "aac", "-map", "0:v:0", "-map", "1:a:0",
            "-shortest", final_output
        ], check=True, capture_output=True)
        print(f"[PostProcess] Final video with audio: {final_output}")
    else:
        print(f"[PostProcess] No TTS generated, subtitles-only video: {video_with_subs}")

def main():
    if len(sys.argv) < 2:
        print("Usage: python post_process.py <video_path> [storyboard.json]")
        sys.exit(1)

    video_path = sys.argv[1]
    story_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(PROJECT_ROOT, "input", "storyboard.json")

    if os.path.exists(story_path):
        with open(story_path, "r", encoding="utf-8") as f:
            scenes = json.load(f)
    else:
        print(f"[ERROR] Story file not found: {story_path}")
        sys.exit(1)

    bgm_path = os.path.join(PROJECT_ROOT, "assets", "bgm.mp3")
    if not os.path.exists(bgm_path):
        bgm_path = None

    output_path = video_path.replace(".mp4", "_final.mp4")
    asyncio.run(process_video(video_path, scenes, output_path, bgm_path=bgm_path))

if __name__ == "__main__":
    main()
