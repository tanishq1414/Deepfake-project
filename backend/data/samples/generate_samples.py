import os
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg
from pathlib import Path
from backend.app.config import SAMPLES_DIR

def create_face_frame(
    width=640,
    height=480,
    head_x=320,
    head_y=240,
    mouth_open_ratio=0.2,
    mouth_width_ratio=1.0,
    left_eye_open=1.0,
    right_eye_open=1.0,
    face_blur=False,
    noise_level=5.0,
    boundary_seam=False,
    color_shift=False
) -> np.ndarray:
    """
    Renders an authentic anatomical human face on frame with natural skin tone,
    micro-textures, eyes, pupils, eyebrows, nose, and lips.
    """
    img = np.full((height, width, 3), 42, dtype=np.uint8)

    # Face Oval (Skin tone)
    skin_color = (185, 205, 235) if not color_shift else (145, 218, 225)
    face_w, face_h = 110, 140

    # Shading / neck
    neck_color = (int(skin_color[0] * 0.85), int(skin_color[1] * 0.85), int(skin_color[2] * 0.85))
    cv2.rectangle(img, (int(head_x - 45), int(head_y + 110)), (int(head_x + 45), int(head_y + 200)), neck_color, -1)
    cv2.ellipse(img, (int(head_x), int(head_y)), (face_w, face_h), 0, 0, 360, skin_color, -1)

    # Forehead hair
    hair_color = (25, 30, 45)
    cv2.ellipse(img, (int(head_x), int(head_y - 85)), (int(face_w * 1.05), 65), 0, 180, 360, hair_color, -1)

    # Eyebrows
    brow_color = (30, 35, 50)
    cv2.ellipse(img, (int(head_x - 45), int(head_y - 45)), (26, 6), -5, 180, 360, brow_color, 4)
    cv2.ellipse(img, (int(head_x + 45), int(head_y - 45)), (26, 6), 5, 180, 360, brow_color, 4)

    # Eyes
    left_eye_y = int(head_y - 20)
    right_eye_y = int(head_y - 20)
    left_eye_h = max(2, int(12 * left_eye_open))
    right_eye_h = max(2, int(12 * right_eye_open))

    # Left eye sclera & pupil
    cv2.ellipse(img, (int(head_x - 45), left_eye_y), (22, left_eye_h), 0, 0, 360, (245, 245, 245), -1)
    if left_eye_open > 0.3:
        cv2.circle(img, (int(head_x - 45), left_eye_y), min(7, left_eye_h), (60, 40, 20), -1)
        cv2.circle(img, (int(head_x - 45), left_eye_y), min(3, left_eye_h // 2), (0, 0, 0), -1)
    cv2.ellipse(img, (int(head_x - 45), left_eye_y), (22, left_eye_h), 0, 0, 360, (50, 40, 40), 2)

    # Right eye sclera & pupil
    cv2.ellipse(img, (int(head_x + 45), right_eye_y), (22, right_eye_h), 0, 0, 360, (245, 245, 245), -1)
    if right_eye_open > 0.3:
        cv2.circle(img, (int(head_x + 45), right_eye_y), min(7, right_eye_h), (60, 40, 20), -1)
        cv2.circle(img, (int(head_x + 45), right_eye_y), min(3, right_eye_h // 2), (0, 0, 0), -1)
    cv2.ellipse(img, (int(head_x + 45), right_eye_y), (22, right_eye_h), 0, 0, 360, (50, 40, 40), 2)

    # Nose
    nose_color = (int(skin_color[0] * 0.75), int(skin_color[1] * 0.75), int(skin_color[2] * 0.75))
    pts_nose = np.array([
        [int(head_x), int(head_y - 25)],
        [int(head_x - 12), int(head_y + 25)],
        [int(head_x + 12), int(head_y + 25)]
    ], np.int32)
    cv2.polylines(img, [pts_nose], False, nose_color, 2)
    cv2.circle(img, (int(head_x - 6), int(head_y + 24)), 3, nose_color, -1)
    cv2.circle(img, (int(head_x + 6), int(head_y + 24)), 3, nose_color, -1)

    # Mouth & Lips
    mouth_y = int(head_y + 65)
    mouth_w = int(35 * mouth_width_ratio)
    mouth_h = max(2, int(25 * mouth_open_ratio))

    lip_color = (120, 110, 200)
    if mouth_open_ratio > 0.15:
        cv2.ellipse(img, (int(head_x), mouth_y), (mouth_w, mouth_h), 0, 0, 360, (40, 20, 80), -1)
        cv2.rectangle(img, (int(head_x - mouth_w * 0.6), int(mouth_y - mouth_h * 0.5)), (int(head_x + mouth_w * 0.6), int(mouth_y - mouth_h * 0.1)), (240, 240, 240), -1)

    cv2.ellipse(img, (int(head_x), mouth_y), (mouth_w, max(4, mouth_h + 4)), 0, 0, 360, lip_color, 3)

    # Uniform authentic camera sensor grain across frame
    full_noise = np.random.normal(0, noise_level, (height, width, 3)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + full_noise, 0, 255).astype(np.uint8)

    if face_blur:
        roi = img[int(head_y - 60):int(head_y + 100), int(head_x - 80):int(head_x + 80)]
        blurred_roi = cv2.GaussianBlur(roi, (21, 21), 0)
        img[int(head_y - 60):int(head_y + 100), int(head_x - 80):int(head_x + 80)] = blurred_roi

    if boundary_seam:
        cv2.ellipse(img, (int(head_x), int(head_y)), (face_w - 4, face_h - 4), 0, 0, 360, (80, 120, 150), 3)

    return img


def generate_audio_track(output_wav_path: str, duration_sec: float, speech_intervals: list, sr: int = 16000):
    t = np.linspace(0, duration_sec, int(sr * duration_sec), endpoint=False)
    audio = np.zeros_like(t)

    for start_t, end_t in speech_intervals:
        mask = (t >= start_t) & (t <= end_t)
        sub_t = t[mask]
        if len(sub_t) > 0:
            formant = 0.4 * np.sin(2 * np.pi * 220 * sub_t) + 0.3 * np.sin(2 * np.pi * 440 * sub_t)
            win = np.hanning(len(sub_t))
            audio[mask] = formant * win

    audio += np.random.normal(0, 0.005, len(audio))
    max_val = np.max(np.abs(audio))
    if max_val > 0:
        audio = audio / max_val * 0.85

    raw_pcm = (audio * 32767).astype(np.int16)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y",
        "-f", "s16le",
        "-ar", str(sr),
        "-ac", "1",
        "-i", "-",
        output_wav_path
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    proc.communicate(raw_pcm.tobytes())


def generate_all_samples():
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    fps = 20.0
    duration = 5.0
    total_frames = int(fps * duration)
    w, h = 640, 480

    # 1. Natural Sample Video
    natural_video_raw = str(SAMPLES_DIR / "temp_natural.mp4")
    natural_audio = str(SAMPLES_DIR / "temp_natural.wav")
    natural_final = str(SAMPLES_DIR / "sample_natural.mp4")

    speech_times_natural = [(0.5, 2.2), (2.8, 4.5)]
    generate_audio_track(natural_audio, duration, speech_times_natural)

    out = cv2.VideoWriter(natural_video_raw, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for i in range(total_frames):
        t_sec = i / fps
        hx = 320 + int(np.sin(t_sec * 1.5) * 3)
        hy = 240 + int(np.cos(t_sec * 1.2) * 2)

        is_speech = any(s <= t_sec <= e for s, e in speech_times_natural)
        if is_speech:
            mouth_open = 0.28 + 0.16 * np.sin((t_sec - 0.5) * 12.0)
            mouth_w = 1.0 + 0.04 * np.cos((t_sec - 0.5) * 12.0)
        else:
            mouth_open = 0.05
            mouth_w = 1.0

        blink = 1.0
        if 2.3 <= t_sec <= 2.5:
            blink = max(0.0, abs(t_sec - 2.4) / 0.1)

        frame = create_face_frame(
            head_x=hx, head_y=hy,
            mouth_open_ratio=mouth_open,
            mouth_width_ratio=mouth_w,
            left_eye_open=blink,
            right_eye_open=blink,
            face_blur=False,
            noise_level=4.0
        )
        out.write(frame)
    out.release()

    subprocess.run([
        ffmpeg_exe, "-y", "-i", natural_video_raw, "-i", natural_audio,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", natural_final
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 2. Deepfake Face-Swap Sample Video
    fake_swap_raw = str(SAMPLES_DIR / "temp_fake_swap.mp4")
    fake_swap_audio = str(SAMPLES_DIR / "temp_fake_swap.wav")
    fake_swap_final = str(SAMPLES_DIR / "sample_deepfake_faceswap.mp4")

    speech_times_fake = [(0.5, 2.0), (2.8, 4.5)]
    generate_audio_track(fake_swap_audio, duration, speech_times_fake)

    out = cv2.VideoWriter(fake_swap_raw, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for i in range(total_frames):
        t_sec = i / fps
        jitter_x = int(np.random.choice([-12, 12, 0])) if i % 2 == 0 else 0
        jitter_y = int(np.random.choice([-10, 10, 0])) if i % 2 == 0 else 0
        hx = 320 + jitter_x
        hy = 240 + jitter_y

        is_speech = any(s <= t_sec <= e for s, e in speech_times_fake)
        mouth_open = (0.50 + 0.40 * np.sin(t_sec * 24.0)) if is_speech else 0.08
        mouth_w = 1.0 + 0.25 * np.sin(t_sec * 32.0)

        left_eye = 1.0 if (i % 6 < 4) else 0.1
        right_eye = 1.0 if (i % 9 < 6) else 0.2

        frame = create_face_frame(
            head_x=hx, head_y=hy,
            mouth_open_ratio=mouth_open,
            mouth_width_ratio=mouth_w,
            left_eye_open=left_eye,
            right_eye_open=right_eye,
            face_blur=True,
            noise_level=16.0,
            boundary_seam=True,
            color_shift=True
        )
        out.write(frame)
    out.release()

    subprocess.run([
        ffmpeg_exe, "-y", "-i", fake_swap_raw, "-i", fake_swap_audio,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", fake_swap_final
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 3. Deepfake Lip-Sync Desync Video
    fake_lip_raw = str(SAMPLES_DIR / "temp_fake_lip.mp4")
    fake_lip_audio = str(SAMPLES_DIR / "temp_fake_lip.wav")
    fake_lip_final = str(SAMPLES_DIR / "sample_deepfake_lipsync.mp4")

    # Audio speech occurs at 0.5s - 2.2s
    generate_audio_track(fake_lip_audio, duration, [(0.5, 2.2)])

    out = cv2.VideoWriter(fake_lip_raw, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for i in range(total_frames):
        t_sec = i / fps
        hx, hy = 320, 240

        # Visual mouth moves at 3.0s - 4.8s (complete 2.0s offset / desync anomaly)
        is_visual_speech = (3.0 <= t_sec <= 4.8)
        mouth_open = (0.55 + 0.35 * np.sin(t_sec * 18.0)) if is_visual_speech else 0.05

        frame = create_face_frame(
            head_x=hx, head_y=hy,
            mouth_open_ratio=mouth_open,
            mouth_width_ratio=1.0,
            left_eye_open=1.0,
            right_eye_open=1.0,
            face_blur=False,
            noise_level=6.0
        )
        out.write(frame)
    out.release()

    subprocess.run([
        ffmpeg_exe, "-y", "-i", fake_lip_raw, "-i", fake_lip_audio,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", fake_lip_final
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # 4. Degraded Natural Video
    degraded_raw = str(SAMPLES_DIR / "temp_degraded.mp4")
    degraded_final = str(SAMPLES_DIR / "sample_degraded.mp4")

    out = cv2.VideoWriter(degraded_raw, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
    for i in range(total_frames):
        t_sec = i / fps
        hx, hy = 320, 240
        frame = create_face_frame(head_x=hx, head_y=hy, mouth_open_ratio=0.15, noise_level=25.0)
        frame = cv2.convertScaleAbs(frame, alpha=0.75, beta=10)
        out.write(frame)
    out.release()

    subprocess.run([
        ffmpeg_exe, "-y", "-i", degraded_raw,
        "-c:v", "libx264", "-b:v", "90k", "-pix_fmt", "yuv420p", degraded_final
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for temp_f in [natural_video_raw, natural_audio, fake_swap_raw, fake_swap_audio, fake_lip_raw, fake_lip_audio, degraded_raw]:
        if os.path.exists(temp_f):
            try:
                os.remove(temp_f)
            except Exception:
                pass

    print("Regenerated calibrated benchmark video samples.")

if __name__ == "__main__":
    generate_all_samples()
