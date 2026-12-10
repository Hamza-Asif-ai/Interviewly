"""Video analysis using OpenCV + MediaPipe: face, eye contact, posture, head pose."""

from __future__ import annotations

import gc
import logging
import math
import os
import time
from typing import Any, Dict, List, Optional, Tuple

from .timing import StepTimeoutError, step_budget

logger = logging.getLogger(__name__)

# Dynamic sampling bounds. Short clips are sampled at ~2 FPS for detail while
# long clips are progressively down-sampled so both get consistent analysis
# without exceeding the per-step timeout.
MIN_SAMPLE_FPS = 0.5
MAX_SAMPLE_FPS = 2.0
MIN_FRAMES = 8
MAX_FRAMES = 240

MAX_FRAME_WIDTH = 320
MAX_FRAME_HEIGHT = 240

# MediaPipe face-mesh landmark indices used for head-pose estimation.
# Sides are the subject's: in an unmirrored image the subject's right eye
# appears on the viewer's left (smaller x).
_NOSE_TIP = 1
_CHIN = 152
_RIGHT_EYE_OUTER = 33
_LEFT_EYE_OUTER = 263
_RIGHT_MOUTH = 61
_LEFT_MOUTH = 291

_POSE_LEFT_SHOULDER = 11
_POSE_RIGHT_SHOULDER = 12

# Canonical 3D facial points (approximate head geometry in cm) used with solvePnP.
# MediaPipe's y axis points down and its z axis points out of the image, hence
# the sign flip relative to a conventional right-handed head model.
_FACE_3D = {
    _NOSE_TIP: (0.0, 0.0, 0.0),
    _CHIN: (0.0, 30.0, 20.0),
    _RIGHT_EYE_OUTER: (-30.0, -20.0, 20.0),
    _LEFT_EYE_OUTER: (30.0, -20.0, 20.0),
    _RIGHT_MOUTH: (-20.0, 20.0, 30.0),
    _LEFT_MOUTH: (20.0, 20.0, 30.0),
}

# Realistic webcam tolerances: a laptop camera sits slightly below eye level and
# candidates naturally nod/turn a little while thinking. A 45-degree turn is
# still clearly "looking away".
EYE_CONTACT_YAW_CONE = 30.0  # degrees
EYE_CONTACT_PITCH_CONE = 22.0  # degrees

# Natural conversational movement (yaw/shoulder jitter below these values) is
# not penalised; only fidgeting beyond them is.
HEAD_YAW_TOLERANCE_DEG = 4.0
SHOULDER_TILT_TOLERANCE_DEG = 2.0


def _is_eye_contact(yaw: float, pitch: float) -> bool:
    """Whether head yaw and pitch (degrees) fall inside the frontal cone."""
    return (
        abs(yaw) <= EYE_CONTACT_YAW_CONE
        and abs(pitch) <= EYE_CONTACT_PITCH_CONE
    )


def _resize_for_mediapipe(frame: Any) -> Any:
    """Shrink a frame to at most 320x240, preserving its aspect ratio."""
    import cv2

    height, width = frame.shape[:2]
    scale = min(MAX_FRAME_WIDTH / width, MAX_FRAME_HEIGHT / height)
    if scale >= 1.0:
        return frame
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _sampling_plan(
    frame_count: int, fps: float
) -> Tuple[int, float, int, float]:
    """Return (target_frames, target_fps, frame_step, duration_seconds).

    The target sampling rate scales down with duration (2 FPS for short clips,
    tapering to 0.5 FPS for very long ones) and the total number of frames is
    bounded so a 20-minute video cannot time out.
    """
    if frame_count > 0 and fps > 0:
        duration = frame_count / fps
        if duration <= 30:
            target_fps = MAX_SAMPLE_FPS
        elif duration <= 120:
            target_fps = 1.5
        elif duration <= 300:
            target_fps = 1.0
        else:
            target_fps = MIN_SAMPLE_FPS
        target_frames = int(round(duration * target_fps))
        target_frames = max(MIN_FRAMES, min(MAX_FRAMES, target_frames))
        frame_step = max(1, frame_count // max(target_frames, 1))
        return target_frames, target_fps, frame_step, duration
    # Unknown duration: sample roughly one frame per second and cap the total.
    return MAX_FRAMES, 1.0, max(1, int(round(fps / 1.0))), 0.0


def _pose_from_face_landmarks(
    landmarks: Any,
    frame_width: int,
    frame_height: int,
) -> Tuple[float, float]:
    """Estimate head yaw and pitch (degrees) from face-mesh landmarks via solvePnP."""
    import cv2
    import numpy as np

    def lp(index: int) -> Any:
        return landmarks.landmark[index]

    point_order = (
        _NOSE_TIP, _CHIN, _RIGHT_EYE_OUTER, _LEFT_EYE_OUTER,
        _RIGHT_MOUTH, _LEFT_MOUTH,
    )
    points_2d = np.array(
        [
            [lp(i).x * frame_width, lp(i).y * frame_height]
            for i in point_order
        ],
        dtype=np.float64,
    )
    points_3d = np.array([_FACE_3D[i] for i in point_order], dtype=np.float64)
    focal_length = frame_width
    camera_matrix = np.array(
        [
            [focal_length, 0, frame_width / 2],
            [0, focal_length, frame_height / 2],
            [0, 0, 1],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1))
    success, rotation_vec, _ = cv2.solvePnP(
        points_3d,
        points_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success:
        return 0.0, 0.0
    rotation_mat, _ = cv2.Rodrigues(rotation_vec)
    yaw = math.degrees(math.asin(float(np.clip(-rotation_mat[2, 0], -1, 1))))
    pitch = math.degrees(math.atan2(rotation_mat[2, 1], rotation_mat[2, 2]))
    return float(yaw), float(pitch)


def _shoulder_tilt_degrees(landmarks: Any) -> Optional[float]:
    """Return the angle of the shoulder line relative to horizontal, in degrees."""
    left = landmarks.landmark[_POSE_LEFT_SHOULDER]
    right = landmarks.landmark[_POSE_RIGHT_SHOULDER]
    dx = right.x - left.x
    dy = right.y - left.y
    if abs(dx) < 1e-6:
        return None
    return math.degrees(math.atan(dy / dx))


def _unavailable() -> Dict[str, Any]:
    return {
        "face_detection_percent": 0.0,
        "eye_contact_percent": 0.0,
        "posture_stability_score": 0.0,
        "head_movement_score": 0.0,
        "frames_analyzed": 0,
        "face_frames": 0,
        "sampled_fps": 0.0,
        "duration_seconds": 0.0,
        "analysis_available": False,
    }


def _analyze_video_impl(
    video_path: str, *, force_sequential: bool = False
) -> Dict[str, Any]:
    """Analyse a practice video and produce visual-performance metrics.

    Sampling adapts to the video duration (~0.5-2 FPS, bounded total frames)
    and thresholds are calibrated for realistic webcam framing:
        face_detection_percent  - % of sampled frames with a detected face
        eye_contact_percent     - % of face frames looking within the frontal cone
        posture_stability_score - 0-10 based on shoulder-tilt variance
        head_movement_score     - 0-10 based on head yaw variance
        frames_analyzed         - number of sampled frames
        face_frames             - number of sampled frames with a detected face
        analysis_available      - False when OpenCV/MediaPipe could not analyse
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    start = time.time()
    budget = step_budget()
    deadline = start + budget
    logger.info(
        "Starting MediaPipe video analysis (dynamic 0.5-2.0 fps, max %dx%d, "
        "hard timeout %.1fs)...",
        MAX_FRAME_WIDTH,
        MAX_FRAME_HEIGHT,
        budget,
    )

    try:
        import cv2
        import mediapipe as mp

        mp_holistic = mp.solutions.holistic
    except ImportError as exc:
        logger.warning("OpenCV/MediaPipe unavailable (%s); skipping visual analysis.", exc)
        logger.info("MediaPipe analysis finished in %.2fs", time.time() - start)
        return _unavailable()

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    raw_fps = float(capture.get(cv2.CAP_PROP_FPS))
    fps = (
        raw_fps if math.isfinite(raw_fps) and 0 < raw_fps <= 1000 else 30.0
    )
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        logger.warning(
            "Video frame count is unknown (%d); sampling by timestamp.", frame_count
        )
    target_frames, target_fps, frame_step, duration = _sampling_plan(frame_count, fps)

    face_frames = 0
    eye_contact_frames = 0
    yaws: List[float] = []
    pitches: List[float] = []
    shoulder_tilts: List[float] = []
    frames_analyzed = 0

    holistic = None
    try:
        holistic = mp_holistic.Holistic(
            static_image_mode=False,
            model_complexity=0,
            refine_face_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    except Exception as exc:  # noqa: BLE001 - never crash on model init failure
        logger.warning(
            "MediaPipe Holistic init failed (%s); skipping visual analysis.", exc
        )
        capture.release()
        logger.info("MediaPipe analysis finished in %.2fs", time.time() - start)
        return _unavailable()

    try:
        index = 0
        samples = 0
        use_seek = not force_sequential
        while samples < target_frames and (frame_count <= 0 or index < frame_count):
            if time.time() >= deadline:
                raise StepTimeoutError(
                    f"MediaPipe video analysis exceeded the {budget:.0f}s hard timeout."
                )
            target = samples * frame_step
            if frame_count > 0 and target >= frame_count:
                break
            if use_seek:
                try:
                    seek_ok = bool(capture.set(cv2.CAP_PROP_POS_FRAMES, target))
                except Exception:  # pragma: no cover - backend may reject seeks
                    seek_ok = False
                if not seek_ok:
                    logger.info("Frame seeking unavailable; sampling sequentially.")
                    use_seek = False
                    capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    index = 0
                    continue
            ok, frame = capture.read()
            if not ok:
                break
            if use_seek:
                index = target + 1
            elif index % frame_step:
                index += 1
                continue
            else:
                index += 1

            small = _resize_for_mediapipe(frame)
            height, width = small.shape[:2]
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            results = holistic.process(rgb)
            samples += 1
            frames_analyzed += 1

            face_landmarks = results.face_landmarks
            if face_landmarks is not None:
                face_frames += 1
                yaw, pitch = _pose_from_face_landmarks(face_landmarks, width, height)
                yaws.append(yaw)
                pitches.append(pitch)
                if _is_eye_contact(yaw, pitch):
                    eye_contact_frames += 1

            pose_landmarks = results.pose_landmarks
            if pose_landmarks is not None:
                tilt = _shoulder_tilt_degrees(pose_landmarks)
                if tilt is not None:
                    shoulder_tilts.append(tilt)
    finally:
        holistic.close()
        capture.release()

    total = max(frames_analyzed, 1)
    face_detection_percent = round(100 * face_frames / total, 1)
    eye_contact_percent = round(
        100 * eye_contact_frames / max(face_frames, 1), 1
    )

    import statistics

    if shoulder_tilts:
        tilt_std = statistics.pstdev(shoulder_tilts)
        excess = max(0.0, tilt_std - SHOULDER_TILT_TOLERANCE_DEG)
        posture_stability_score = round(max(0.0, min(10.0, 10 - 1.2 * excess)), 2)
    else:
        posture_stability_score = 0.0

    if yaws:
        yaw_std = statistics.pstdev(yaws)
        excess = max(0.0, yaw_std - HEAD_YAW_TOLERANCE_DEG)
        head_movement_score = round(max(0.0, min(10.0, 10 - 0.9 * excess)), 2)
    else:
        head_movement_score = 0.0

    sampled_fps = (
        round(frames_analyzed / duration, 2) if duration > 0 else round(target_fps, 2)
    )
    logger.info(
        "Video analysis: %d/%d frames, face=%s%%, eye_contact=%s%%, ~%.2f fps",
        frames_analyzed,
        target_frames,
        face_detection_percent,
        eye_contact_percent,
        sampled_fps,
    )
    logger.info("MediaPipe analysis finished in %.2fs", time.time() - start)
    gc.collect()
    return {
        "face_detection_percent": face_detection_percent,
        "eye_contact_percent": eye_contact_percent,
        "posture_stability_score": posture_stability_score,
        "head_movement_score": head_movement_score,
        "frames_analyzed": frames_analyzed,
        "face_frames": face_frames,
        "sampled_fps": sampled_fps,
        "duration_seconds": round(duration, 2),
        "analysis_available": True,
    }


def _remove_file(path: str | None) -> None:
    """Best-effort removal of a temporary file."""
    if not path:
        return
    try:
        os.remove(path)
    except OSError as exc:
        logger.warning("Could not remove temporary video %s: %s", path, exc)


def _transcode_to_mp4(video_path: str) -> str | None:
    """Transcode a video to a temporary H.264 MP4 for reliable frame seeking.

    Browser webcam recordings (``.webm``) frequently report an unknown frame
    count and a zero FPS, which makes OpenCV's ``CAP_PROP_POS_FRAMES`` seeking
    return only the first frame. Normalising to MP4 restores accurate frame
    count, FPS and seeking across the full recording. Returns the temporary
    path, or ``None`` if ffmpeg is unavailable or the transcode fails.
    """
    import subprocess
    import tempfile

    try:
        from .transcription import _get_ffmpeg_exe

        ffmpeg_exe = _get_ffmpeg_exe()
    except Exception as exc:  # noqa: BLE001 - ffmpeg is optional for analysis
        logger.warning("ffmpeg unavailable for video normalization (%s).", exc)
        return None
    if not ffmpeg_exe:
        logger.warning("ffmpeg unavailable for video normalization.")
        return None

    fd, temp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    command = [
        ffmpeg_exe,
        "-y",
        "-i",
        video_path,
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-an",
        temp_path,
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except Exception as exc:  # noqa: BLE001 - fall back on any transcode failure
        logger.warning("ffmpeg video normalization failed (%s).", exc)
        _remove_file(temp_path)
        return None
    if result.returncode != 0:
        logger.warning(
            "ffmpeg video normalization failed (rc=%s): %s",
            result.returncode,
            (result.stderr or "")[-500:],
        )
        _remove_file(temp_path)
        return None
    logger.info("Normalized video to temporary MP4 for analysis: %s", temp_path)
    return temp_path


def _needs_normalization(video_path: str) -> bool:
    """Whether the video should be transcoded before frame extraction.

    Triggers for browser ``.webm`` recordings or when OpenCV reports an
    unusable frame count (<= 2) or FPS (<= 0).
    """
    if video_path.lower().endswith(".webm"):
        return True
    try:
        import cv2
    except ImportError:
        return False
    try:
        probe = cv2.VideoCapture(video_path)
    except Exception:  # noqa: BLE001 - let the analyzer report open failures
        return False
    try:
        fps = float(probe.get(cv2.CAP_PROP_FPS))
        frame_count = int(probe.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        probe.release()
    return frame_count <= 2 or not (fps > 0)


def analyze_video(video_path: str) -> dict[str, Any]:
    """Analyse a practice video, normalising browser recordings as needed.

    ``.webm`` webcam captures (and files whose frame count/FPS are unusable)
    are transcoded to a temporary MP4 so frame seeking spans the whole
    recording. The temporary file is always removed afterwards, and if ffmpeg
    fails the analyzer falls back to sequential frame reads.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    force_sequential = False
    temp_mp4: str | None = None
    if _needs_normalization(video_path):
        temp_mp4 = _transcode_to_mp4(video_path)
        if temp_mp4:
            video_path = temp_mp4
        else:
            logger.warning(
                "Video normalization failed; using sequential frame reads."
            )
            force_sequential = True

    try:
        return _analyze_video_impl(
            video_path, force_sequential=force_sequential
        )
    finally:
        _remove_file(temp_mp4)
