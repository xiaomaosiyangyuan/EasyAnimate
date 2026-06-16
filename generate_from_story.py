import asyncio
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
from diffusers import (AutoencoderKL, DDIMScheduler,
                       DPMSolverMultistepScheduler,
                       EulerAncestralDiscreteScheduler,
                       EulerDiscreteScheduler, PNDMScheduler)
from omegaconf import OmegaConf
from PIL import Image
from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

from easyanimate.models.autoencoder_magvit import AutoencoderKLMagvit
from easyanimate.models.transformer3d import Transformer3DModel
from easyanimate.pipeline.pipeline_easyanimate import EasyAnimatePipeline
from easyanimate.pipeline.pipeline_easyanimate_inpaint import \
    EasyAnimateInpaintPipeline
from easyanimate.utils.lora_utils import merge_lora, unmerge_lora
from easyanimate.utils.utils import get_image_to_video_latent, save_videos_grid

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

INPUT_DIR     = os.path.join(PROJECT_ROOT, "input")
ASSETS_DIR    = os.path.join(PROJECT_ROOT, "assets")
OUTPUT_DIR    = os.path.join(PROJECT_ROOT, "output")
STORY_FILE    = os.path.join(INPUT_DIR, "story.txt")
STORYBOARD    = os.path.join(INPUT_DIR, "storyboard.json")

CONFIG_PATH   = os.path.join(PROJECT_ROOT, "config/easyanimate_video_slicevae_motion_module_v3.yaml")
MODEL_NAME    = os.path.join(PROJECT_ROOT, "models/Diffusion_Transformer/EasyAnimateV3-XL-2-InP-512x512")

SAMPLE_SIZE   = [384, 672]
VIDEO_LENGTH  = 49
FPS           = 24
SAMPLER       = "DPM++"
GUIDANCE      = 7.0
STEPS         = 25
DTYPE         = torch.bfloat16

NEGATIVE_PROMPT = (
    "The video is not of a high quality, it has a low resolution, and the audio quality is not clear. "
    "Strange motion trajectory, a poor composition and deformed video, low resolution, duplicate and ugly, "
    "strange body structure, long and strange neck, bad teeth, bad eyes, bad limbs, bad hands, "
    "rotating camera, blurry camera, shaking camera. Deformation, low-resolution, blurry, ugly, distortion."
)
STYLE_SUFFIX = ", high quality, masterpiece, best quality, highres, ultra-detailed, fantastic."

os.makedirs(ASSETS_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(INPUT_DIR, exist_ok=True)

def load_story_scenes():
    if os.path.exists(STORYBOARD):
        with open(STORYBOARD, "r", encoding="utf-8") as f:
            scenes = json.load(f)
        print(f"[INFO] Loaded {len(scenes)} scenes from storyboard.json")
        return scenes

    story_path = STORY_FILE
    if len(sys.argv) > 1:
        arg_path = sys.argv[1]
        if os.path.isfile(arg_path):
            story_path = arg_path
        elif os.path.isfile(os.path.join(INPUT_DIR, arg_path)):
            story_path = os.path.join(INPUT_DIR, arg_path)

    if not os.path.exists(story_path):
        print(f"[ERROR] No story file found.")
        print(f"        Place a .txt in {INPUT_DIR}/ or pass path as argument.")
        print(f"        Or create {STORYBOARD} with a JSON array of scenes.")
        sys.exit(1)

    print(f"[INFO] Reading story from: {story_path}")

    with open(story_path, "rb") as f:
        raw = f.read()

    encodings = ["utf-8", "gbk", "gb2312", "gb18030", "latin-1"]
    text = None
    for enc in encodings:
        try:
            text = raw.decode(enc).strip()
            if enc != "utf-8":
                print(f"[INFO] Detected encoding: {enc}")
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        text = raw.decode("utf-8", errors="replace").strip()
        print("[WARN] Fallback to utf-8 with replace")

    raw_paras = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]

    MIN_CHARS = 60
    MAX_CHARS = 200

    merged = []
    buf = ""
    for para in raw_paras:
        para_clean = re.sub(r'\s+', ' ', para)
        if len(buf) + len(para_clean) <= MAX_CHARS:
            buf = (buf + "，" + para_clean) if buf else para_clean
        else:
            if buf:
                merged.append(buf)
            buf = para_clean

    if buf:
        merged.append(buf)

    short_merged = []
    buf = ""
    for para in merged:
        if len(buf) + len(para) <= MAX_CHARS and len(buf) < MIN_CHARS:
            buf = (buf + "，" + para) if buf else para
        else:
            if buf:
                short_merged.append(buf)
            buf = para
    if buf:
        short_merged.append(buf)

    scenes = []
    for i, para in enumerate(short_merged):
        scenes.append({
            "scene": i + 1,
            "prompt": para + STYLE_SUFFIX,
            "video_length": VIDEO_LENGTH,
            "seed": 42 + i,
        })
    print(f"[INFO] Split story into {len(scenes)} scenes (merged from {len(raw_paras)} paragraphs)")
    return scenes

def save_last_frame(video_tensor, scene_idx):
    frame = video_tensor[0, :, -1]
    frame = frame.transpose(0, 1).transpose(1, 2)
    frame = (frame * 255).numpy().astype(np.uint8)
    img = Image.fromarray(frame)
    path = os.path.join(ASSETS_DIR, f"scene_{scene_idx:03d}_last.png")
    img.save(path)
    return path

def save_first_frame(video_tensor, scene_idx):
    frame = video_tensor[0, :, 0]
    frame = frame.transpose(0, 1).transpose(1, 2)
    frame = (frame * 255).numpy().astype(np.uint8)
    img = Image.fromarray(frame)
    path = os.path.join(ASSETS_DIR, f"scene_{scene_idx:03d}_first.png")
    img.save(path)
    return path

def concat_videos_ffmpeg(clip_paths, output_path):
    list_file = os.path.join(OUTPUT_DIR, "_concat_list.txt")
    with open(list_file, "w") as f:
        for p in clip_paths:
            f.write(f"file '{os.path.abspath(p)}'\n")
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file,
        "-c", "copy", output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    os.remove(list_file)

def init_pipeline():
    config = OmegaConf.load(CONFIG_PATH)

    transformer = Transformer3DModel.from_pretrained_2d(
        MODEL_NAME,
        subfolder="transformer",
        transformer_additional_kwargs=OmegaConf.to_container(config['transformer_additional_kwargs'])
    ).to(DTYPE)

    if OmegaConf.to_container(config['vae_kwargs'])['enable_magvit']:
        vae_class = AutoencoderKLMagvit
    else:
        vae_class = AutoencoderKL
    vae = vae_class.from_pretrained(MODEL_NAME, subfolder="vae").to(DTYPE)

    clip_image_encoder = CLIPVisionModelWithProjection.from_pretrained(
        MODEL_NAME, subfolder="image_encoder"
    ).to("cuda", DTYPE)
    clip_image_processor = CLIPImageProcessor.from_pretrained(
        MODEL_NAME, subfolder="image_encoder"
    )

    scheduler_map = {
        "Euler": EulerDiscreteScheduler,
        "Euler A": EulerAncestralDiscreteScheduler,
        "DPM++": DPMSolverMultistepScheduler,
        "PNDM": PNDMScheduler,
        "DDIM": DDIMScheduler,
    }
    scheduler = scheduler_map[SAMPLER](**OmegaConf.to_container(config['noise_scheduler_kwargs']))

    pipeline = EasyAnimateInpaintPipeline.from_pretrained(
        MODEL_NAME,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
        torch_dtype=DTYPE,
        clip_image_encoder=clip_image_encoder,
        clip_image_processor=clip_image_processor,
    )
    pipeline.to("cuda")
    pipeline.enable_model_cpu_offload()
    return pipeline, vae

def generate_scene(pipeline, vae, prompt, scene_idx, seed, video_length, start_image_path=None):
    video_length_aligned = int(video_length // vae.mini_batch_encoder * vae.mini_batch_encoder) if video_length != 1 else 1

    if start_image_path and os.path.exists(start_image_path):
        start_img = Image.open(start_image_path).convert("RGB")
        start_img = start_img.resize((SAMPLE_SIZE[1], SAMPLE_SIZE[0]))
        input_video, input_video_mask, clip_image = get_image_to_video_latent(
            start_img, None, video_length=video_length_aligned, sample_size=SAMPLE_SIZE
        )
        print(f"[Scene {scene_idx}] Using reference: {start_image_path}")
    else:
        input_video, input_video_mask, clip_image = get_image_to_video_latent(
            None, None, video_length=video_length_aligned, sample_size=SAMPLE_SIZE
        )

    generator = torch.Generator(device="cuda").manual_seed(seed)

    with torch.no_grad():
        sample = pipeline(
            prompt,
            video_length=video_length_aligned,
            negative_prompt=NEGATIVE_PROMPT,
            height=SAMPLE_SIZE[0],
            width=SAMPLE_SIZE[1],
            generator=generator,
            guidance_scale=GUIDANCE,
            num_inference_steps=STEPS,
            video=input_video,
            mask_video=input_video_mask,
            clip_image=clip_image,
        ).videos

    return sample

def main():
    scenes = load_story_scenes()
    if not scenes:
        print("[ERROR] No scenes found.")
        sys.exit(1)

    print(f"[INFO] Starting generation of {len(scenes)} scenes...")
    pipeline, vae = init_pipeline()
    print("[INFO] Pipeline initialized. Generating scenes...\n")

    clip_paths = []
    ref_image = None

    for i, scene in enumerate(scenes):
        scene_idx = scene.get("scene", i + 1)
        prompt = scene["prompt"]
        vlen = scene.get("video_length", VIDEO_LENGTH)
        seed = scene.get("seed", 42 + i)
        print(f"\n{'='*60}")
        print(f"[Scene {scene_idx}/{len(scenes)}] Generating...")
        print(f"  Prompt: {prompt[:100]}...")
        print(f"  Frames: {vlen} | Seed: {seed}")
        start = time.time()

        sample = generate_scene(pipeline, vae, prompt, scene_idx, seed, vlen, ref_image)

        last_path = save_last_frame(sample, scene_idx)
        first_path = save_first_frame(sample, scene_idx)
        ref_image = last_path

        clip_path = os.path.join(OUTPUT_DIR, f"scene_{scene_idx:03d}.mp4")
        save_videos_grid(sample, clip_path, fps=FPS)
        clip_paths.append(clip_path)

        elapsed = time.time() - start
        print(f"  Done in {elapsed:.1f}s -> {clip_path}")

    final_path = os.path.join(OUTPUT_DIR, "final_video.mp4")
    print(f"\n{'='*60}")
    print(f"[INFO] Merging {len(clip_paths)} clips into {final_path} ...")
    concat_videos_ffmpeg(clip_paths, final_path)
    print(f"[INFO] Final video saved: {final_path}")

    scenes_meta = os.path.join(OUTPUT_DIR, "_scenes.json")
    with open(scenes_meta, "w", encoding="utf-8") as f:
        json.dump(scenes, f, ensure_ascii=False, indent=2)
    print(f"[INFO] Scene metadata saved: {scenes_meta}")

    total_frames = sum(s.get("video_length", VIDEO_LENGTH) for s in scenes)
    total_seconds = total_frames / FPS
    print(f"[INFO] Total: {len(scenes)} scenes, {total_frames} frames, ~{total_seconds:.1f}s at {FPS}fps")
    print(f"[INFO] Assets saved in: {ASSETS_DIR}/")
    print(f"[INFO] Individual clips: {OUTPUT_DIR}/")

    # === Post-processing: subtitles + TTS voiceover + BGM ===
    print(f"\n{'='*60}")
    print(f"[PostProcess] Adding subtitles, TTS voiceover, and BGM...")

    try:
        from post_process import process_video
        bgm_path = os.path.join(PROJECT_ROOT, "assets", "bgm.mp3")
        if not os.path.exists(bgm_path):
            bgm_path = None
            print("[PostProcess] No bgm.mp3 found in assets/, skipping BGM")

        final_with_audio = os.path.join(OUTPUT_DIR, "final_video_with_audio.mp4")
        asyncio.run(process_video(final_path, scenes, final_with_audio, fps=FPS, bgm_path=bgm_path))
        print(f"[PostProcess] Done! Final video with audio: {final_with_audio}")
    except Exception as e:
        print(f"[PostProcess] Error: {e}")
        print("[PostProcess] You can manually run: python post_process.py output/final_video.mp4")

if __name__ == "__main__":
    main()
