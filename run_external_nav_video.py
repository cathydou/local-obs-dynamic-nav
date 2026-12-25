"""Record the MiniGrid blocked-corridor run as a video.

Copied from the Step-9 scenario runner, then changed to capture
MiniGrid frames while the robot goes to the goal, sees the blocked
corridor, and continues to arrival.
"""

import os
import shutil
import subprocess

import numpy as np
import pygame

from external_nav_adapter import ExternalNavAdapter
from external_nav_interface import require_external_nav_interface_frozen
from minigrid_blocked_corridor_env import MINIGRID_BLOCK_XY
from minigrid_external_system import MiniGridExternalSystem
from run_external_nav_sim import BLOCK_AFTER_POSE, MAX_GRID_STEPS, _block_is_visible

VIDEO_DIR = "results"
FRAME_DIR = os.path.join(VIDEO_DIR, "external_nav_video_frames")
VIDEO_PATH = os.path.join(VIDEO_DIR, "external_nav_blocked_corridor.mp4")
VIDEO_FPS = 4
CAPTION_HEIGHT = 56


def _font(size):
    pygame.font.init()
    for name in ("Hiragino Sans GB", "PingFang SC", "Arial Unicode MS"):
        path = pygame.font.match_font(name)
        if path:
            return pygame.font.Font(path, size)
    return pygame.font.Font(None, size)


def _annotate(frame, caption):
    rgb = np.asarray(frame, dtype=np.uint8)
    # MiniGrid get_frame returns (height, width, 3).
    height, width = rgb.shape[0], rgb.shape[1]
    canvas = pygame.Surface((width, height + CAPTION_HEIGHT))
    canvas.fill((255, 255, 255))
    tile = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    canvas.blit(tile, (0, 0))
    pygame.draw.rect(canvas, (28, 28, 28), (0, height, width, CAPTION_HEIGHT))
    text = _font(22).render(caption, True, (255, 255, 255))
    canvas.blit(text, (16, height + 16))
    annotated = pygame.surfarray.array3d(canvas)
    return np.transpose(annotated, (1, 0, 2))


def _write_frame(frames, frame, caption):
    frames.append(_annotate(frame, caption))


def record_blocked_corridor_video(seed=0):
    require_external_nav_interface_frozen()
    pygame.font.init()
    if os.path.isdir(FRAME_DIR):
        shutil.rmtree(FRAME_DIR)
    os.makedirs(FRAME_DIR, exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    system = MiniGridExternalSystem(render_mode="rgb_array")
    adapter = ExternalNavAdapter(system.height, system.width)
    observation = system.reset(seed=seed)
    adapter.reset_memory()
    adapter.set_goal_xy(system.goal_xy())

    frames = []
    last_action = None
    blocked = False
    seen_block = False
    arrived = False
    caption = "沿通道去目标"

    def capture():
        _write_frame(frames, system.capture_frame(), caption)

    capture()

    try:
        for _ in range(MAX_GRID_STEPS):
            command = adapter.step(observation, last_action)
            if blocked and _block_is_visible(observation):
                seen_block = True
                caption = "看见堵点，改道绕行"
                capture()

            if system.reached_goal():
                arrived = True
                caption = "到达目标"
                capture()
                break
            if command["action"] is None:
                break

            observation = system.execute_chassis_actions(
                command["chassis_actions"],
                after_action=capture,
            )
            last_action = command["action"]

            if not blocked and system.pose_xy() == BLOCK_AFTER_POSE:
                observation = system.block_corridor()
                blocked = True
                caption = "通道被堵"
                capture()

            if system.reached_goal():
                arrived = True
                caption = "到达目标"
                capture()
                break
            if system.truncated:
                break
    finally:
        system.close()

    if not blocked:
        raise RuntimeError("Video scenario ended before the corridor was blocked")
    if not seen_block:
        raise RuntimeError("Video scenario never saw the blocked corridor cell")
    if not arrived:
        raise RuntimeError("Video scenario failed to arrive after the corridor was blocked")
    if not frames:
        raise RuntimeError("Video scenario captured no frames")

    for _ in range(VIDEO_FPS):
        frames.append(frames[-1])

    for index, frame in enumerate(frames):
        surface = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
        pygame.image.save(surface, os.path.join(FRAME_DIR, f"frame_{index:04d}.png"))

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(VIDEO_FPS),
            "-i",
            os.path.join(FRAME_DIR, "frame_%04d.png"),
            "-pix_fmt",
            "yuv420p",
            VIDEO_PATH,
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    print(f"frames={len(frames)} video={VIDEO_PATH} block={MINIGRID_BLOCK_XY}")
    return VIDEO_PATH


if __name__ == "__main__":
    record_blocked_corridor_video()
