import argparse
import os
from pathlib import Path
import cv2
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.config import OUTPUT_DIR, RenderConfig
from src.languages_25 import LANGUAGES_25
from src.tree_3d import build_language_bubbles, build_scene, rotate_camera_space

BUBBLE_PALETTE = [
    (255, 88, 98),
    (92, 208, 255),
    (255, 210, 82),
    (120, 230, 155),
    (255, 138, 215),
    (185, 145, 255),
]


def load_font(size: int):
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default()


def _vignette_mask(width: int, height: int) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = (xx - width * 0.5) / (width * 0.5)
    ny = (yy - height * 0.5) / (height * 0.5)
    dist = np.sqrt(nx * nx + ny * ny)
    mask = np.clip(1.0 - 0.42 * (dist ** 1.75), 0.50, 1.0)
    return mask[..., None]


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0)
    return float(t * t * (3.0 - 2.0 * t))


def _project_from_camera(
    points: np.ndarray,
    yaw: float,
    pitch: float,
    cam_pos: np.ndarray,
    fov: float,
    width: int,
    height: int,
):
    rot = rotate_camera_space(points, yaw, pitch)
    rel = rot - cam_pos[None, :]
    depth = np.maximum(0.35, rel[:, 2])
    px = (width * 0.5 + rel[:, 0] * fov / depth).astype(np.int32)
    py = (height * 0.48 - rel[:, 1] * fov / depth).astype(np.int32)
    return rel, depth, px, py


def render_video(cfg: RenderConfig) -> Path:
    cfg.output_file.parent.mkdir(parents=True, exist_ok=True)
    silent_path = OUTPUT_DIR / f"_xmas_silent_{os.getpid()}.mp4"

    width = cfg.width if cfg.width % 16 == 0 else ((cfg.width + 15) // 16) * 16
    height = cfg.height if cfg.height % 16 == 0 else ((cfg.height + 15) // 16) * 16

    scene = build_scene(seed=cfg.seed)
    bubbles = build_language_bubbles(len(LANGUAGES_25))
    rng = np.random.default_rng(cfg.seed + 100)
    snow = rng.uniform([-1.0, -1.0, 0.0], [1.0, 1.0, 1.0], (420, 3)).astype(np.float32)
    vignette = _vignette_mask(width, height)

    writer = imageio.get_writer(
        str(silent_path),
        fps=cfg.fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=16,
    )

    font_lang = load_font(34)
    font_wish = load_font(42)
    font_tag = load_font(18)

    total_frames = cfg.fps * cfg.seconds
    light_mask = scene.kinds == "light"
    star_mask = scene.kinds == "star"
    n_langs = len(LANGUAGES_25)

    try:
        for frame_idx in range(total_frames):
            if frame_idx % 100 == 0 or frame_idx == total_frames - 1:
                print(f"Rendering frame {frame_idx + 1}/{total_frames}", flush=True)

            t = frame_idx / max(1, total_frames - 1)
            slot_f = t * n_langs
            active_idx = min(int(slot_f), n_langs - 1)
            local_t = slot_f - active_idx

            # Orbit so active bubble faces front, then fly camera straight toward it
            anchor = bubbles[active_idx]
            target_yaw = -np.arctan2(anchor[0], anchor[2]) + np.pi * 0.5
            prev = bubbles[max(0, active_idx - 1)]
            prev_yaw = -np.arctan2(prev[0], prev[2]) + np.pi * 0.5
            yaw = prev_yaw + (target_yaw - prev_yaw) * _smoothstep(0.0, 0.35, local_t)
            pitch = 0.08 * np.sin(t * np.pi * 4.0)

            rot_bubbles = rotate_camera_space(bubbles, yaw, pitch)
            target_b = rot_bubbles[active_idx]

            dive = _smoothstep(0.08, 0.55, local_t) * (1.0 - _smoothstep(0.75, 1.0, local_t))
            home_cam = np.array([0.0, 0.15, -6.1], dtype=np.float32)
            # Stop just in front of the bubble so it stays readable instead of clipping behind the lens
            dive_cam = np.array([target_b[0] * 0.72, target_b[1] * 0.72, target_b[2] - 2.35], dtype=np.float32)
            cam_pos = home_cam + (dive_cam - home_cam) * dive
            fov = 1420.0 + 420.0 * dive
            reveal = _smoothstep(0.0, 0.05, t)

            rotated = rotate_camera_space(scene.points, yaw, pitch)
            _, depth, px, py = _project_from_camera(scene.points, yaw, pitch, cam_pos, fov, width, height)

            y_norm = 1.0 - np.clip((scene.points[:, 1] + 1.45) / 3.9, 0.0, 1.0)
            visible = (y_norm <= reveal) | star_mask

            base = np.full((height, width, 3), (6, 9, 17), dtype=np.uint8)
            glow = np.zeros((height, width, 3), dtype=np.uint8)

            fog = np.clip(1.22 - (depth - 2.5) * 0.11, 0.42, 1.0)[:, None]
            col_frame = scene.colors * fog
            pulse = 0.62 + 0.38 * np.sin(2.0 * np.pi * 2.4 * t + scene.phases[light_mask])
            col_frame[light_mask] *= pulse[:, None]
            col_frame = np.clip(col_frame, 0, 255).astype(np.uint8)

            order = np.argsort(-depth)
            for idx in order:
                if not visible[idx]:
                    continue
                x, y = int(px[idx]), int(py[idx])
                if 0 <= x < width and 0 <= y < height:
                    kind = scene.kinds[idx]
                    radius = max(1, int(scene.sizes[idx] * (4.8 / depth[idx])))
                    rgb = (int(col_frame[idx, 0]), int(col_frame[idx, 1]), int(col_frame[idx, 2]))
                    cv2.circle(base, (x, y), radius, rgb, -1)
                    if kind in ("light", "star", "ribbon"):
                        cv2.circle(glow, (x, y), radius * 2, rgb, -1)

            snow[:, 1] -= 0.008
            snow[:, 0] += 0.003 * np.sin(t * 5.5 + snow[:, 2] * 12.0)
            snow[snow[:, 1] < -1.0, 1] = 1.0
            for sx, sy, sz in snow:
                ix = int((sx * 0.5 + 0.5) * width)
                iy = int((sy * 0.5 + 0.5) * height)
                cv2.circle(base, (ix, iy), 1 if sz < 0.45 else 2, (215, 228, 245), -1)

            bloom = cv2.GaussianBlur(glow, (0, 0), sigmaX=18, sigmaY=18)
            frame = np.clip(
                base.astype(np.float32) * vignette + bloom.astype(np.float32) * 0.78,
                0,
                255,
            ).astype(np.uint8)

            _, b_depth, b_px, b_py = _project_from_camera(bubbles, yaw, pitch, cam_pos, fov, width, height)
            overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            odraw = ImageDraw.Draw(overlay)

            for i in np.argsort(-b_depth):
                lang_name, wish = LANGUAGES_25[i]
                col = BUBBLE_PALETTE[i % len(BUBBLE_PALETTE)]
                bx, by = int(b_px[i]), int(b_py[i])
                is_active = i == active_idx

                if is_active:
                    r = int(np.clip(28 + 195 * dive, 28, 230))
                    odraw.ellipse((bx - r - 28, by - r - 28, bx + r + 28, by + r + 28), fill=(col[0], col[1], col[2], 70))
                    odraw.ellipse((bx - r, by - r, bx + r, by + r), fill=(10, 16, 30, 225), outline=(col[0], col[1], col[2], 255), width=5)
                    hr = max(8, r // 4)
                    odraw.ellipse((bx - r // 2 - hr, by - r // 2 - hr, bx - r // 2 + hr, by - r // 2 + hr), fill=(255, 255, 255, 115))
                    if dive > 0.35:
                        ta = int(np.clip((dive - 0.35) / 0.45, 0.0, 1.0) * 255)
                        odraw.text((bx, by - 26), lang_name.upper(), fill=(col[0], col[1], col[2], ta), font=font_lang, anchor="mm")
                        odraw.text((bx, by + 26), wish, fill=(255, 246, 210, ta), font=font_wish, anchor="mm")
                else:
                    r = int(np.clip(72.0 / b_depth[i], 8, 20))
                    if 0 <= bx < width and 0 <= by < height:
                        odraw.ellipse((bx - r, by - r, bx + r, by + r), fill=(col[0], col[1], col[2], 175), outline=(255, 250, 230, 200), width=2)
                        odraw.text((bx, by), lang_name[:3].upper(), fill=(10, 14, 24, 235), font=font_tag, anchor="mm")

            base_rgba = Image.fromarray(frame).convert("RGBA")
            frame = np.array(Image.alpha_composite(base_rgba, overlay).convert("RGB"))
            writer.append_data(frame)
    finally:
        writer.close()

    os.replace(silent_path, cfg.output_file)
    print(f"Saved (video only, no audio): {cfg.output_file}", flush=True)
    return cfg.output_file


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=int, default=75, help="Total duration (3s per bubble for 25)")
    args = parser.parse_args()
    render_video(RenderConfig(seconds=args.seconds))