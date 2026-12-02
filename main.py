from dataclasses import dataclass
from enum import Enum
import math
from pathlib import Path
import random
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np


HAND_MODEL_FILENAME = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

SEGMENTER_MODEL_FILENAME = "selfie_segmenter_landscape.tflite"
SEGMENTER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
    "selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite"
)

HOLD_DURATION_SECONDS = 0.5
TRIGGER_COOLDOWN_SECONDS = 1.8
PARTY_EFFECT_DURATION_SECONDS = 4.2
MAX_HANDS = 2

WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


class GestureType(Enum):
    NONE = "None"
    HEART = "Heart"
    THUMBS_UP = "Thumbs Up"
    THUMBS_DOWN = "Thumbs Down"
    PEACE = "Peace Sign"
    OPEN_PALM = "Open Palm"


class ParticleKind(Enum):
    HEART = "heart"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    BALLOON = "balloon"
    CONFETTI = "confetti"
    FIREWORK = "firework"
    LASER = "laser"
    BOKEH = "bokeh"
    SPARKLE = "sparkle"


@dataclass
class Particle:
    kind: ParticleKind
    x: float
    y: float
    vx: float
    vy: float
    size: float
    color: tuple[int, int, int]
    age: float
    lifetime: float
    angle: float = 0.0
    angular_velocity: float = 0.0
    sway_phase: float = 0.0
    sway_amplitude: float = 0.0
    gravity: float = 0.0
    behind_person: bool = False
    variant: int = 0


@dataclass
class SpriteData:
    bgr: np.ndarray
    alpha: np.ndarray


def calculate_distance(point_a, point_b) -> float:
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def ensure_model_file(filename: str, url: str) -> Path:
    model_path = Path(__file__).resolve().parent / filename
    if not model_path.exists():
        print(f"Downloading MediaPipe model to {model_path}...")
        urllib.request.urlretrieve(url, str(model_path))
    return model_path


def blend_patch(
    frame: np.ndarray,
    patch_bgr: np.ndarray,
    patch_alpha: np.ndarray,
    center_x: int,
    center_y: int,
) -> None:
    frame_height, frame_width = frame.shape[:2]
    patch_height, patch_width = patch_bgr.shape[:2]

    left = center_x - patch_width // 2
    top = center_y - patch_height // 2
    right = left + patch_width
    bottom = top + patch_height

    src_left = max(0, -left)
    src_top = max(0, -top)
    src_right = patch_width - max(0, right - frame_width)
    src_bottom = patch_height - max(0, bottom - frame_height)

    dst_left = max(0, left)
    dst_top = max(0, top)
    dst_right = min(frame_width, right)
    dst_bottom = min(frame_height, bottom)

    if dst_left >= dst_right or dst_top >= dst_bottom:
        return

    roi = frame[dst_top:dst_bottom, dst_left:dst_right]
    cropped_bgr = patch_bgr[src_top:src_bottom, src_left:src_right]
    cropped_alpha = patch_alpha[src_top:src_bottom, src_left:src_right, np.newaxis]

    blended = roi.astype(np.float32) * (1.0 - cropped_alpha) + cropped_bgr.astype(np.float32) * cropped_alpha
    roi[:] = np.clip(blended, 0, 255).astype(np.uint8)


def draw_rounded_capsule(
    canvas_bgr: np.ndarray,
    canvas_alpha: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    alpha_value: float = 1.0,
) -> None:
    cv2.line(canvas_bgr, p1, p2, color, radius * 2, cv2.LINE_AA)
    cv2.line(canvas_alpha, p1, p2, alpha_value, radius * 2, cv2.LINE_AA)


class SpriteFactory:
    def __init__(self) -> None:
        self._cache: dict[tuple, SpriteData] = {}

    def get_heart_sprite(self, color: tuple[int, int, int]) -> SpriteData:
        key = ("heart", color)
        if key not in self._cache:
            self._cache[key] = self._build_heart_sprite(color)
        return self._cache[key]

    def get_thumb_sprite(self, up_sign: int, badge_color: tuple[int, int, int]) -> SpriteData:
        key = ("thumb", up_sign, badge_color)
        if key not in self._cache:
            self._cache[key] = self._build_thumb_sprite(up_sign, badge_color)
        return self._cache[key]

    def get_balloon_sprite(self, color: tuple[int, int, int]) -> SpriteData:
        key = ("balloon", color)
        if key not in self._cache:
            self._cache[key] = self._build_balloon_sprite(color)
        return self._cache[key]

    def _build_heart_sprite(self, base_color: tuple[int, int, int]) -> SpriteData:
        dim = 160
        center = dim // 2
        radius = 52

        steps = 120
        points = []
        for idx in range(steps):
            t = math.tau * idx / steps
            hx = 16.0 * (math.sin(t) ** 3)
            hy = -(13.0 * math.cos(t) - 5.0 * math.cos(2 * t) - 2.0 * math.cos(3 * t) - math.cos(4 * t))
            points.append((int(center + hx / 17.0 * radius), int(center + hy / 17.0 * radius)))

        contour = np.array(points, dtype=np.int32)
        mask = np.zeros((dim, dim), dtype=np.float32)
        cv2.fillPoly(mask, [contour], 1.0, cv2.LINE_AA)

        glow_alpha = cv2.GaussianBlur(mask, (31, 31), 0) * 0.55
        glow_bgr = np.zeros((dim, dim, 3), dtype=np.float32)
        glow_bgr[:, :] = np.array(base_color, dtype=np.float32)

        yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
        dist = np.hypot((xx - (center - radius * 0.35)) / (radius * 1.45), (yy - (center - radius * 0.35)) / (radius * 1.45))
        dist = np.clip(dist, 0.0, 1.2)

        light_color = np.clip(np.array(base_color, dtype=np.float32) * 1.35 + np.array([75, 85, 95]), 0, 255)
        mid_color = np.array(base_color, dtype=np.float32)
        dark_color = np.array(base_color, dtype=np.float32) * 0.45

        body_bgr = np.zeros((dim, dim, 3), dtype=np.float32)
        for ch in range(3):
            highlight_mix = np.clip(1.0 - dist, 0.0, 1.0)
            shadow_mix = np.clip(dist - 0.55, 0.0, 0.65) / 0.65
            channel_val = mid_color[ch] * (1.0 - highlight_mix) + light_color[ch] * highlight_mix
            channel_val = channel_val * (1.0 - shadow_mix * 0.65) + dark_color[ch] * (shadow_mix * 0.65)
            body_bgr[:, :, ch] = channel_val

        spec_mask = np.zeros((dim, dim), dtype=np.float32)
        cv2.ellipse(spec_mask, (center - 20, center - 18), (14, 8), -38, 0, 360, 0.78, -1, cv2.LINE_AA)
        cv2.ellipse(spec_mask, (center + 20, center - 16), (6, 4), 25, 0, 360, 0.35, -1, cv2.LINE_AA)
        spec_mask = cv2.GaussianBlur(spec_mask, (7, 7), 0) * mask

        combined_alpha = np.clip(np.maximum(mask, glow_alpha), 0.0, 1.0)
        combined_bgr = glow_bgr * (1.0 - mask[:, :, np.newaxis]) + body_bgr * mask[:, :, np.newaxis]
        combined_bgr = combined_bgr * (1.0 - spec_mask[:, :, np.newaxis]) + 255.0 * spec_mask[:, :, np.newaxis]

        return SpriteData(
            bgr=np.clip(combined_bgr, 0, 255).astype(np.uint8),
            alpha=combined_alpha,
        )

    def _build_thumb_sprite(self, up_sign: int, badge_color: tuple[int, int, int]) -> SpriteData:
        dim = 176
        center = dim // 2
        badge_radius = 64

        yy, xx = np.mgrid[0:dim, 0:dim].astype(np.float32)
        radial = np.hypot(xx - center, yy - center) / badge_radius
        badge_mask = np.clip((1.0 - radial) * 18.0 + 0.5, 0.0, 1.0)
        glow_mask = np.exp(-np.maximum(0.0, radial - 0.85) * 3.8) * 0.55

        light_badge = np.clip(np.array(badge_color, dtype=np.float32) * 1.4 + 60.0, 0, 255)
        dark_badge = np.array(badge_color, dtype=np.float32) * 0.45
        grad_t = np.clip((yy - (center - badge_radius)) / (2.0 * badge_radius), 0.0, 1.0)

        badge_bgr = np.zeros((dim, dim, 3), dtype=np.float32)
        for ch in range(3):
            badge_bgr[:, :, ch] = light_badge[ch] * (1.0 - grad_t) + dark_badge[ch] * grad_t

        glass_arc = np.zeros((dim, dim), dtype=np.float32)
        cv2.ellipse(glass_arc, (center - 10, center - 24), (40, 22), -12, 0, 360, 0.35, -1, cv2.LINE_AA)
        glass_arc = cv2.GaussianBlur(glass_arc, (11, 11), 0) * badge_mask
        badge_bgr = badge_bgr * (1.0 - glass_arc[:, :, np.newaxis]) + 255.0 * glass_arc[:, :, np.newaxis]

        rim_mask = np.zeros((dim, dim), dtype=np.float32)
        cv2.circle(rim_mask, (center, center), badge_radius - 1, 0.8, 2, cv2.LINE_AA)
        badge_bgr = badge_bgr * (1.0 - rim_mask[:, :, np.newaxis]) + 255.0 * rim_mask[:, :, np.newaxis]

        hand_bgr = np.zeros((dim, dim, 3), dtype=np.float32)
        hand_alpha = np.zeros((dim, dim), dtype=np.float32)

        shadow_mask = np.zeros((dim, dim), dtype=np.float32)
        hand_shape_mask = np.zeros((dim, dim), dtype=np.float32)

        palm_center = (center + 2, center + 6 * up_sign)
        cv2.ellipse(hand_shape_mask, palm_center, (22, 22), 0, 0, 360, 1.0, -1, cv2.LINE_AA)

        thumb_base = (center - 2, center - 8 * up_sign)
        thumb_mid = (center + 4, center - 24 * up_sign)
        thumb_tip = (center + 1, center - 38 * up_sign)
        cv2.line(hand_shape_mask, thumb_base, thumb_mid, 1.0, 20, cv2.LINE_AA)
        cv2.line(hand_shape_mask, thumb_mid, thumb_tip, 1.0, 16, cv2.LINE_AA)

        finger_offsets = (-10, 0, 10, 19)
        for idx, fy_offset in enumerate(finger_offsets):
            fy = center + fy_offset * up_sign
            fw = 17 - idx
            cv2.line(hand_shape_mask, (center + 4, fy), (center + 4 + fw, fy), 1.0, 11, cv2.LINE_AA)

        cv2.ellipse(shadow_mask, (palm_center[0] + 3, palm_center[1] + 5), (23, 23), 0, 0, 360, 0.45, -1, cv2.LINE_AA)
        cv2.line(
            shadow_mask,
            (thumb_base[0] + 3, thumb_base[1] + 5),
            (thumb_tip[0] + 3, thumb_tip[1] + 5),
            0.45,
            18,
            cv2.LINE_AA,
        )
        shadow_mask = cv2.GaussianBlur(shadow_mask, (13, 13), 0) * badge_mask

        gold_light = np.array([120, 235, 255], dtype=np.float32)
        gold_mid = np.array([45, 190, 255], dtype=np.float32)
        gold_dark = np.array([18, 120, 215], dtype=np.float32)

        hand_grad = np.clip((xx - (center - 24)) / 56.0, 0.0, 1.0)
        hand_vert = np.clip((yy - (center - 42)) / 84.0, 0.0, 1.0)
        shade_factor = np.clip(0.5 * hand_grad + 0.5 * hand_vert, 0.0, 1.0)
        for ch in range(3):
            low = gold_light[ch] * (1.0 - shade_factor) + gold_mid[ch] * shade_factor
            hand_bgr[:, :, ch] = low * (1.0 - shade_factor * 0.55) + gold_dark[ch] * (shade_factor * 0.55)

        hand_alpha = hand_shape_mask

        for idx, fy_offset in enumerate(finger_offsets):
            fy = center + fy_offset * up_sign
            fw = 16 - idx
            crease_y = fy + 5 * up_sign
            cv2.line(hand_bgr, (center + 4, crease_y), (center + 3 + fw, crease_y), (18, 105, 195), 2, cv2.LINE_AA)
            cv2.line(hand_bgr, (center + 5, fy - 2 * up_sign), (center + 1 + fw, fy - 2 * up_sign), (165, 248, 255), 2, cv2.LINE_AA)

        cv2.line(hand_bgr, (center - 1, center - 24 * up_sign), (center - 1, center - 35 * up_sign), (195, 252, 255), 3, cv2.LINE_AA)

        cuff_color = (165, 95, 35) if up_sign == 1 else (115, 55, 130)
        cuff_light = (225, 155, 75) if up_sign == 1 else (175, 105, 190)
        cuff_x1 = center - 34
        cuff_x2 = center - 15
        cuff_y_a = center - 12 * up_sign
        cuff_y_b = center + 24 * up_sign
        cuff_y1 = min(cuff_y_a, cuff_y_b)
        cuff_y2 = max(cuff_y_a, cuff_y_b)
        draw_rounded_capsule(hand_bgr, hand_alpha, (cuff_x1 + 5, cuff_y1 + 5), (cuff_x1 + 5, cuff_y2 - 5), 8, cuff_color, 1.0)
        draw_rounded_capsule(hand_bgr, hand_alpha, (cuff_x2 - 5, cuff_y1 + 5), (cuff_x2 - 5, cuff_y2 - 5), 8, cuff_color, 1.0)
        cv2.rectangle(hand_bgr, (cuff_x1 + 4, cuff_y1), (cuff_x2 - 4, cuff_y2), cuff_color, -1)
        cv2.rectangle(hand_alpha, (cuff_x1 + 4, cuff_y1), (cuff_x2 - 4, cuff_y2), 1.0, -1)
        highlight_y = cuff_y1 + 3 if up_sign == 1 else cuff_y2 - 3
        cv2.line(hand_bgr, (cuff_x1 + 6, highlight_y), (cuff_x2 - 6, highlight_y), cuff_light, 2, cv2.LINE_AA)
        cv2.circle(hand_bgr, (center - 25, center + 14 * up_sign), 3, (245, 245, 255), -1, cv2.LINE_AA)

        base_alpha = np.clip(np.maximum(badge_mask * 0.9, glow_mask), 0.0, 1.0)
        base_bgr = badge_bgr * badge_mask[:, :, np.newaxis] + np.array(badge_color, dtype=np.float32) * (1.0 - badge_mask[:, :, np.newaxis])
        base_bgr = base_bgr * (1.0 - shadow_mask[:, :, np.newaxis])

        final_bgr = base_bgr * (1.0 - hand_alpha[:, :, np.newaxis]) + hand_bgr * hand_alpha[:, :, np.newaxis]
        final_alpha = np.clip(np.maximum(base_alpha, hand_alpha), 0.0, 1.0)

        return SpriteData(
            bgr=np.clip(final_bgr, 0, 255).astype(np.uint8),
            alpha=final_alpha,
        )

    def _build_balloon_sprite(self, color: tuple[int, int, int]) -> SpriteData:
        width, height = 128, 156
        cx, cy = width // 2, 68
        rx, ry = 44, 56

        mask = np.zeros((height, width), dtype=np.float32)
        cv2.ellipse(mask, (cx, cy), (rx, ry), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
        knot = np.array([(cx - 7, cy + ry + 5), (cx + 7, cy + ry + 5), (cx, cy + ry - 3)], dtype=np.int32)
        cv2.fillPoly(mask, [knot], 1.0, cv2.LINE_AA)

        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
        dist = np.hypot((xx - (cx - rx * 0.34)) / (rx * 1.65), (yy - (cy - ry * 0.34)) / (ry * 1.65))
        dist = np.clip(dist, 0.0, 1.25)

        light_c = np.clip(np.array(color, dtype=np.float32) * 1.35 + 80.0, 0, 255)
        mid_c = np.array(color, dtype=np.float32)
        dark_c = np.array(color, dtype=np.float32) * 0.42

        body_bgr = np.zeros((height, width, 3), dtype=np.float32)
        for ch in range(3):
            hi = np.clip(1.0 - dist, 0.0, 1.0)
            sh = np.clip(dist - 0.55, 0.0, 0.7) / 0.7
            val = mid_c[ch] * (1.0 - hi) + light_c[ch] * hi
            val = val * (1.0 - sh * 0.65) + dark_c[ch] * (sh * 0.65)
            body_bgr[:, :, ch] = val

        spec = np.zeros((height, width), dtype=np.float32)
        cv2.ellipse(spec, (cx - 15, cy - 20), (10, 18), -22, 0, 360, 0.75, -1, cv2.LINE_AA)
        cv2.circle(spec, (cx - 8, cy - 39), 4, 0.85, -1, cv2.LINE_AA)
        spec = cv2.GaussianBlur(spec, (7, 7), 0) * mask

        body_bgr = body_bgr * (1.0 - spec[:, :, np.newaxis]) + 255.0 * spec[:, :, np.newaxis]

        return SpriteData(
            bgr=np.clip(body_bgr, 0, 255).astype(np.uint8),
            alpha=mask * 0.94,
        )


class HandTracker:
    def __init__(self, max_hands: int = MAX_HANDS) -> None:
        self._use_legacy_solutions = hasattr(mp, "solutions")
        self._last_timestamp_ms = 0

        if self._use_legacy_solutions:
            self._detector = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=0.6,
                min_tracking_confidence=0.6,
            )
        else:
            model_path = ensure_model_file(HAND_MODEL_FILENAME, HAND_MODEL_URL)
            base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=0.6,
                min_hand_presence_confidence=0.6,
                min_tracking_confidence=0.6,
            )
            self._detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame: np.ndarray) -> list:
        if self._use_legacy_solutions:
            results = self._detector.process(rgb_frame)
            if not results.multi_hand_landmarks:
                return []
            return [hand.landmark for hand in results.multi_hand_landmarks]

        timestamp_ms = max(self._last_timestamp_ms + 1, int(time.monotonic() * 1000))
        self._last_timestamp_ms = timestamp_ms
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = self._detector.detect_for_video(mp_image, timestamp_ms)
        return list(results.hand_landmarks) if results.hand_landmarks else []

    def close(self) -> None:
        self._detector.close()


class PersonSegmenter:
    def __init__(self) -> None:
        self._use_legacy_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "selfie_segmentation")
        self._last_timestamp_ms = 0

        if self._use_legacy_solutions:
            self._segmenter = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=1)
        else:
            model_path = ensure_model_file(SEGMENTER_MODEL_FILENAME, SEGMENTER_MODEL_URL)
            base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.ImageSegmenterOptions(
                base_options=base_options,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                output_confidence_masks=True,
            )
            self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)

    def segment_person_mask(self, rgb_frame: np.ndarray) -> np.ndarray:
        frame_h, frame_w = rgb_frame.shape[:2]

        if self._use_legacy_solutions:
            result = self._segmenter.process(rgb_frame)
            raw_mask = result.segmentation_mask
        else:
            timestamp_ms = max(self._last_timestamp_ms + 1, int(time.monotonic() * 1000))
            self._last_timestamp_ms = timestamp_ms
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._segmenter.segment_for_video(mp_image, timestamp_ms)
            if not result.confidence_masks:
                return np.zeros((frame_h, frame_w), dtype=np.float32)
            masks = result.confidence_masks
            raw_mask = (masks[1] if len(masks) > 1 else masks[0]).numpy_view()

        if raw_mask.shape[:2] != (frame_h, frame_w):
            raw_mask = cv2.resize(raw_mask, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)

        refined = np.clip((raw_mask - 0.35) / 0.35, 0.0, 1.0).astype(np.float32)
        return cv2.GaussianBlur(refined, (11, 11), 0)

    def close(self) -> None:
        self._segmenter.close()


class GestureClassifier:
    def classify(self, hands_landmarks: list) -> GestureType:
        if not hands_landmarks:
            return GestureType.NONE

        if len(hands_landmarks) == 2 and self._is_two_hand_heart(hands_landmarks[0], hands_landmarks[1]):
            return GestureType.HEART

        for landmarks in hands_landmarks:
            gesture = self._classify_single_hand(landmarks)
            if gesture != GestureType.NONE:
                return gesture

        return GestureType.NONE

    def _classify_single_hand(self, landmarks: list) -> GestureType:
        palm_size = calculate_distance(landmarks[WRIST], landmarks[MIDDLE_MCP])
        if palm_size < 1e-4:
            return GestureType.NONE

        index_open = self._is_finger_extended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_TIP)
        middle_open = self._is_finger_extended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP)
        ring_open = self._is_finger_extended(landmarks, RING_MCP, RING_PIP, RING_TIP)
        pinky_open = self._is_finger_extended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_TIP)

        if self._is_open_palm(landmarks, palm_size, index_open, middle_open, ring_open, pinky_open):
            return GestureType.OPEN_PALM

        if self._is_peace_sign(landmarks, palm_size, index_open, middle_open, ring_open, pinky_open):
            return GestureType.PEACE

        if self._is_finger_heart(landmarks, palm_size, middle_open, ring_open, pinky_open):
            return GestureType.HEART

        if not index_open and not middle_open and not ring_open and not pinky_open:
            thumb_direction = self._detect_vertical_thumb(landmarks, palm_size)
            if thumb_direction != GestureType.NONE:
                return thumb_direction

        return GestureType.NONE

    def _is_finger_extended(self, landmarks: list, mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
        wrist = landmarks[WRIST]
        mcp = landmarks[mcp_idx]
        pip = landmarks[pip_idx]
        tip = landmarks[tip_idx]
        return (
            calculate_distance(wrist, tip) > calculate_distance(wrist, pip) * 1.12
            and calculate_distance(mcp, tip) > calculate_distance(mcp, pip) * 1.08
        )

    def _is_two_hand_heart(self, hand_a: list, hand_b: list) -> bool:
        palm_a = calculate_distance(hand_a[WRIST], hand_a[MIDDLE_MCP])
        palm_b = calculate_distance(hand_b[WRIST], hand_b[MIDDLE_MCP])
        avg_palm = (palm_a + palm_b) * 0.5
        if avg_palm < 1e-4:
            return False

        thumbs_distance = calculate_distance(hand_a[THUMB_TIP], hand_b[THUMB_TIP])
        index_tips_distance = calculate_distance(hand_a[INDEX_TIP], hand_b[INDEX_TIP])
        avg_index_y = (hand_a[INDEX_TIP].y + hand_b[INDEX_TIP].y) * 0.5
        avg_thumb_y = (hand_a[THUMB_TIP].y + hand_b[THUMB_TIP].y) * 0.5

        hand_a_curved = calculate_distance(hand_a[THUMB_TIP], hand_a[INDEX_TIP]) > palm_a * 0.35
        hand_b_curved = calculate_distance(hand_b[THUMB_TIP], hand_b[INDEX_TIP]) > palm_b * 0.35

        return (
            thumbs_distance < avg_palm * 0.85
            and index_tips_distance < avg_palm * 0.85
            and avg_index_y < avg_thumb_y - avg_palm * 0.15
            and hand_a_curved
            and hand_b_curved
        )

    def _is_open_palm(
        self,
        landmarks: list,
        palm_size: float,
        index_open: bool,
        middle_open: bool,
        ring_open: bool,
        pinky_open: bool,
    ) -> bool:
        if not (index_open and middle_open and ring_open and pinky_open):
            return False
        thumb_spread = calculate_distance(landmarks[THUMB_TIP], landmarks[PINKY_MCP]) > palm_size * 0.9
        fingers_spread = calculate_distance(landmarks[INDEX_TIP], landmarks[PINKY_TIP]) > palm_size * 0.65
        return thumb_spread and fingers_spread

    def _is_peace_sign(
        self,
        landmarks: list,
        palm_size: float,
        index_open: bool,
        middle_open: bool,
        ring_open: bool,
        pinky_open: bool,
    ) -> bool:
        if not (index_open and middle_open and not ring_open and not pinky_open):
            return False
        return calculate_distance(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) > palm_size * 0.32

    def _is_finger_heart(
        self,
        landmarks: list,
        palm_size: float,
        middle_open: bool,
        ring_open: bool,
        pinky_open: bool,
    ) -> bool:
        if middle_open or ring_open or pinky_open:
            return False
        pinch_distance = calculate_distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
        index_extension = calculate_distance(landmarks[INDEX_MCP], landmarks[INDEX_TIP])
        thumb_extension = calculate_distance(landmarks[THUMB_CMC], landmarks[THUMB_TIP])
        tips_above_wrist = (
            landmarks[THUMB_TIP].y < landmarks[WRIST].y
            and landmarks[INDEX_TIP].y < landmarks[WRIST].y
        )
        return (
            pinch_distance < palm_size * 0.42
            and index_extension > palm_size * 0.48
            and thumb_extension > palm_size * 0.55
            and tips_above_wrist
        )

    def _detect_vertical_thumb(self, landmarks: list, palm_size: float) -> GestureType:
        thumb_tip = landmarks[THUMB_TIP]
        thumb_ip = landmarks[THUMB_IP]
        thumb_mcp = landmarks[THUMB_MCP]
        index_mcp = landmarks[INDEX_MCP]

        if calculate_distance(thumb_tip, index_mcp) < palm_size * 0.52:
            return GestureType.NONE

        dx = abs(thumb_tip.x - thumb_mcp.x)
        dy = thumb_tip.y - thumb_mcp.y
        if abs(dy) < dx * 1.15:
            return GestureType.NONE

        if thumb_tip.y < thumb_ip.y < thumb_mcp.y and thumb_tip.y < index_mcp.y:
            return GestureType.THUMBS_UP

        if thumb_tip.y > thumb_ip.y > thumb_mcp.y and thumb_tip.y > index_mcp.y:
            return GestureType.THUMBS_DOWN

        return GestureType.NONE


class GestureDebouncer:
    def __init__(
        self,
        hold_duration: float = HOLD_DURATION_SECONDS,
        cooldown_duration: float = TRIGGER_COOLDOWN_SECONDS,
    ) -> None:
        self._hold_duration = hold_duration
        self._cooldown_duration = cooldown_duration
        self._current_gesture = GestureType.NONE
        self._hold_start_time = 0.0
        self._last_trigger_time = -cooldown_duration

    def update(self, detected_gesture: GestureType, current_time: float) -> tuple[GestureType, float]:
        if detected_gesture == GestureType.NONE:
            self._current_gesture = GestureType.NONE
            self._hold_start_time = 0.0
            return GestureType.NONE, 0.0

        if detected_gesture != self._current_gesture:
            self._current_gesture = detected_gesture
            self._hold_start_time = current_time
            return GestureType.NONE, 0.0

        elapsed = current_time - self._hold_start_time
        progress = min(1.0, elapsed / self._hold_duration)

        if elapsed >= self._hold_duration and (current_time - self._last_trigger_time) >= self._cooldown_duration:
            self._last_trigger_time = current_time
            self._hold_start_time = current_time
            return detected_gesture, 1.0

        return GestureType.NONE, progress


class ReactionEffectSystem:
    def __init__(self) -> None:
        self._particles: list[Particle] = []
        self._sprite_factory = SpriteFactory()
        self._party_age = PARTY_EFFECT_DURATION_SECONDS
        self._party_clock = 0.0
        self._party_next_burst_time = 0.0
        self._rim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        self._spawners = {
            GestureType.HEART: self._spawn_hearts,
            GestureType.THUMBS_UP: self._spawn_thumbs_up,
            GestureType.THUMBS_DOWN: self._spawn_thumbs_down,
            GestureType.PEACE: self._spawn_confetti_and_balloons,
            GestureType.OPEN_PALM: self._spawn_party_lasers_and_fireworks,
        }
        self._drawers = {
            ParticleKind.HEART: self._draw_heart_sprite_particle,
            ParticleKind.THUMBS_UP: self._draw_thumbs_up_sprite_particle,
            ParticleKind.THUMBS_DOWN: self._draw_thumbs_down_sprite_particle,
            ParticleKind.BALLOON: self._draw_balloon_sprite_particle,
            ParticleKind.CONFETTI: self._draw_confetti_particle,
            ParticleKind.FIREWORK: self._draw_firework_particle,
            ParticleKind.LASER: self._draw_laser_particle,
            ParticleKind.BOKEH: self._draw_bokeh_particle,
            ParticleKind.SPARKLE: self._draw_sparkle_particle,
        }

    def has_background_effects(self) -> bool:
        return self._party_age < PARTY_EFFECT_DURATION_SECONDS or any(p.behind_person for p in self._particles)

    def trigger(self, gesture: GestureType, frame_width: int, frame_height: int) -> None:
        spawner = self._spawners.get(gesture)
        if spawner is not None:
            spawner(frame_width, frame_height)

    def update(self, dt: float, frame_width: int, frame_height: int) -> None:
        self._party_clock += dt
        if self._party_age < PARTY_EFFECT_DURATION_SECONDS:
            self._party_age += dt
            if self._party_clock >= self._party_next_burst_time and self._party_age < PARTY_EFFECT_DURATION_SECONDS - 0.8:
                self._spawn_firework_burst(frame_width, frame_height)
                self._party_next_burst_time = self._party_clock + random.uniform(0.45, 0.8)

        alive_particles: list[Particle] = []
        for particle in self._particles:
            particle.age += dt
            if particle.age >= particle.lifetime:
                continue

            sway_offset = math.cos(particle.age * 3.2 + particle.sway_phase) * particle.sway_amplitude
            particle.x += (particle.vx + sway_offset) * dt
            particle.y += particle.vy * dt
            particle.vy += particle.gravity * dt
            particle.angle += particle.angular_velocity * dt
            alive_particles.append(particle)

        self._particles = alive_particles

    def render_background(self, frame: np.ndarray, person_mask: np.ndarray | None) -> None:
        party_strength = self._compute_party_strength()
        has_bg_particles = any(p.behind_person for p in self._particles)
        if party_strength <= 0.01 and not has_bg_particles:
            return

        bg_canvas = frame.copy()
        if party_strength > 0.01:
            tint_color = np.array([45, 10, 55], dtype=np.float32)
            darkened = bg_canvas.astype(np.float32) * (1.0 - 0.58 * party_strength) + tint_color * (0.35 * party_strength)
            bg_canvas = np.clip(darkened, 0, 255).astype(np.uint8)
            self._render_party_atmosphere(bg_canvas, party_strength)

        self._render_particle_group(bg_canvas, behind_person=True)

        if person_mask is None:
            frame[:] = bg_canvas
            return

        mask_3d = person_mask[:, :, np.newaxis]
        rim_mask = np.clip(cv2.dilate(person_mask, self._rim_kernel) - person_mask, 0.0, 1.0)[:, :, np.newaxis]
        rim_hue = self._current_party_color()
        rim_layer = np.array(rim_hue, dtype=np.float32) * rim_mask * (party_strength * 0.75)

        composited = bg_canvas.astype(np.float32) * (1.0 - mask_3d) + frame.astype(np.float32) * mask_3d + rim_layer
        frame[:] = np.clip(composited, 0, 255).astype(np.uint8)

    def render_foreground(self, frame: np.ndarray) -> None:
        self._render_particle_group(frame, behind_person=False)

    def _render_particle_group(self, target_frame: np.ndarray, behind_person: bool) -> None:
        for particle in self._particles:
            if particle.behind_person != behind_person:
                continue
            life_ratio = particle.age / particle.lifetime
            alpha = self._compute_smooth_alpha(life_ratio)
            if alpha <= 0.01:
                continue
            drawer = self._drawers.get(particle.kind)
            if drawer is not None:
                drawer(target_frame, particle, alpha, life_ratio)

    def _compute_party_strength(self) -> float:
        if self._party_age >= PARTY_EFFECT_DURATION_SECONDS:
            return 0.0
        ratio = self._party_age / PARTY_EFFECT_DURATION_SECONDS
        if ratio < 0.12:
            return ratio / 0.12
        if ratio > 0.72:
            return max(0.0, 1.0 - (ratio - 0.72) / 0.28)
        return 1.0

    def _current_party_color(self) -> tuple[int, int, int]:
        phase = self._party_clock * 3.5
        b = int(135 + 120 * math.sin(phase))
        g = int(120 + 110 * math.sin(phase + 2.1))
        r = int(145 + 110 * math.sin(phase + 4.2))
        return (max(40, b), max(40, g), max(40, r))

    def _compute_smooth_alpha(self, life_ratio: float) -> float:
        fade_in_end = 0.12
        fade_out_start = 0.58
        if life_ratio < fade_in_end:
            return life_ratio / fade_in_end
        if life_ratio > fade_out_start:
            return max(0.0, 1.0 - (life_ratio - fade_out_start) / (1.0 - fade_out_start))
        return 1.0

    def _render_party_atmosphere(self, canvas: np.ndarray, strength: float) -> None:
        height, width = canvas.shape[:2]
        light_layer = np.zeros_like(canvas, dtype=np.uint8)
        colors = (
            (255, 80, 220),
            (255, 225, 50),
            (90, 255, 160),
            (70, 140, 255),
            (220, 70, 255),
        )

        anchors = (
            (0, 0, 1.0),
            (width, 0, -1.0),
            (width // 2, 0, 0.0),
        )
        for anchor_idx, (ox, oy, base_bias) in enumerate(anchors):
            for beam_idx in range(4):
                sweep = math.sin(self._party_clock * (2.2 + beam_idx * 0.45) + anchor_idx * 1.7 + beam_idx)
                angle = math.radians(90.0 + base_bias * 28.0 + sweep * 38.0 + (beam_idx - 1.5) * 16.0)
                length = max(width, height) * 1.4
                spread = math.radians(4.2 + 1.5 * math.sin(self._party_clock * 4.0 + beam_idx))
                p1 = (ox, oy)
                p2 = (int(ox + math.cos(angle - spread) * length), int(oy + math.sin(angle - spread) * length))
                p3 = (int(ox + math.cos(angle + spread) * length), int(oy + math.sin(angle + spread) * length))
                color = colors[(anchor_idx * 2 + beam_idx) % len(colors)]

                cv2.fillConvexPoly(light_layer, np.array([p1, p2, p3], dtype=np.int32), tuple(int(c * 0.28 * strength) for c in color), cv2.LINE_AA)
                core_end = (int(ox + math.cos(angle) * length), int(oy + math.sin(angle) * length))
                cv2.line(light_layer, p1, core_end, tuple(int(c * 0.55 * strength) for c in color), 5, cv2.LINE_AA)
                cv2.line(light_layer, p1, core_end, (int(140 * strength), int(140 * strength), int(140 * strength)), 2, cv2.LINE_AA)

        pulse = 0.75 + 0.25 * math.sin(self._party_clock * 9.0)
        canvas[:] = cv2.add(canvas, (light_layer.astype(np.float32) * pulse).astype(np.uint8))

    def _spawn_hearts(self, width: int, height: int) -> None:
        palette = ((80, 50, 255), (120, 60, 255), (165, 90, 255), (55, 35, 225))
        for _ in range(13):
            self._particles.append(
                Particle(
                    kind=ParticleKind.HEART,
                    x=random.uniform(width * 0.14, width * 0.86),
                    y=random.uniform(height * 0.62, height * 0.96),
                    vx=random.uniform(-18.0, 18.0),
                    vy=random.uniform(-225.0, -135.0),
                    size=random.uniform(44.0, 76.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(1.9, 2.8),
                    sway_phase=random.uniform(0.0, math.tau),
                    sway_amplitude=random.uniform(22.0, 52.0),
                )
            )
        self._spawn_sparkles(width, height, ((190, 150, 255), (255, 225, 255)), 12, behind_person=False)

    def _spawn_thumbs_up(self, width: int, height: int) -> None:
        self._spawn_thumb_badges(width, height, ParticleKind.THUMBS_UP, ((255, 185, 50), (240, 150, 25), (255, 205, 85)))
        self._spawn_sparkles(width, height, ((80, 235, 255), (255, 255, 255)), 12, behind_person=False)

    def _spawn_thumbs_down(self, width: int, height: int) -> None:
        self._spawn_thumb_badges(width, height, ParticleKind.THUMBS_DOWN, ((155, 75, 195), (120, 65, 175), (130, 80, 220)))
        self._spawn_sparkles(width, height, ((190, 140, 255), (225, 205, 245)), 8, behind_person=False)

    def _spawn_thumb_badges(
        self,
        width: int,
        height: int,
        kind: ParticleKind,
        palette: tuple[tuple[int, int, int], ...],
    ) -> None:
        for _ in range(7):
            self._particles.append(
                Particle(
                    kind=kind,
                    x=random.uniform(width * 0.16, width * 0.84),
                    y=random.uniform(height * 0.62, height * 0.94),
                    vx=random.uniform(-16.0, 16.0),
                    vy=random.uniform(-205.0, -140.0),
                    size=random.uniform(68.0, 96.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(1.9, 2.6),
                    sway_phase=random.uniform(0.0, math.tau),
                    sway_amplitude=random.uniform(18.0, 40.0),
                )
            )

    def _spawn_confetti_and_balloons(self, width: int, height: int) -> None:
        palette = (
            (75, 85, 255),
            (55, 215, 255),
            (105, 235, 115),
            (255, 175, 55),
            (235, 95, 225),
        )
        for _ in range(8):
            self._particles.append(
                Particle(
                    kind=ParticleKind.BALLOON,
                    x=random.uniform(width * 0.1, width * 0.9),
                    y=random.uniform(height * 0.74, height * 1.04),
                    vx=random.uniform(-16.0, 16.0),
                    vy=random.uniform(-235.0, -155.0),
                    size=random.uniform(64.0, 98.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(2.3, 3.2),
                    sway_phase=random.uniform(0.0, math.tau),
                    sway_amplitude=random.uniform(24.0, 48.0),
                )
            )
        for _ in range(42):
            self._particles.append(
                Particle(
                    kind=ParticleKind.CONFETTI,
                    x=random.uniform(width * 0.08, width * 0.92),
                    y=random.uniform(height * 0.25, height * 0.85),
                    vx=random.uniform(-130.0, 130.0),
                    vy=random.uniform(-280.0, -120.0),
                    size=random.uniform(9.0, 15.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(1.9, 2.8),
                    angle=random.uniform(0.0, math.tau),
                    angular_velocity=random.uniform(-7.0, 7.0),
                    sway_phase=random.uniform(0.0, math.tau),
                    sway_amplitude=random.uniform(22.0, 52.0),
                    gravity=145.0,
                )
            )

    def _spawn_party_lasers_and_fireworks(self, width: int, height: int) -> None:
        self._party_age = 0.0
        self._party_next_burst_time = self._party_clock + 0.55

        palette = (
            (255, 80, 230),
            (80, 245, 255),
            (255, 225, 65),
            (110, 255, 165),
            (95, 130, 255),
        )
        for _ in range(2):
            self._spawn_firework_burst(width, height)

        for idx in range(10):
            origin_x = width * (0.08 + 0.092 * idx)
            origin_y = float(height + 10)
            beam_angle = math.radians(-90.0 + random.uniform(-34.0, 34.0))
            self._particles.append(
                Particle(
                    kind=ParticleKind.LASER,
                    x=origin_x,
                    y=origin_y,
                    vx=0.0,
                    vy=0.0,
                    size=float(max(width, height)) * 1.35,
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(2.2, 3.2),
                    angle=beam_angle,
                    angular_velocity=random.uniform(-0.55, 0.55),
                    sway_phase=random.uniform(0.0, math.tau),
                    behind_person=True,
                )
            )

        for _ in range(18):
            self._particles.append(
                Particle(
                    kind=ParticleKind.BOKEH,
                    x=random.uniform(width * 0.05, width * 0.95),
                    y=random.uniform(height * 0.12, height * 0.88),
                    vx=random.uniform(-20.0, 20.0),
                    vy=random.uniform(-45.0, -15.0),
                    size=random.uniform(24.0, 58.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(2.0, 3.4),
                    sway_phase=random.uniform(0.0, math.tau),
                    behind_person=True,
                )
            )

        self._spawn_sparkles(width, height, ((255, 240, 180), (255, 170, 255), (180, 255, 255)), 16, behind_person=False)

    def _spawn_firework_burst(self, width: int, height: int) -> None:
        palette = (
            (90, 245, 255),
            (255, 225, 70),
            (255, 95, 220),
            (110, 255, 170),
            (90, 140, 255),
        )
        center_x = random.uniform(width * 0.14, width * 0.86)
        center_y = random.uniform(height * 0.12, height * 0.52)
        burst_color = random.choice(palette)
        spark_count = 26
        for idx in range(spark_count):
            angle = (math.tau * idx / spark_count) + random.uniform(-0.08, 0.08)
            speed = random.uniform(135.0, 300.0)
            self._particles.append(
                Particle(
                    kind=ParticleKind.FIREWORK,
                    x=center_x,
                    y=center_y,
                    vx=math.cos(angle) * speed,
                    vy=math.sin(angle) * speed - 30.0,
                    size=random.uniform(4.5, 7.5),
                    color=burst_color,
                    age=0.0,
                    lifetime=random.uniform(1.1, 1.7),
                    angle=angle,
                    gravity=85.0,
                    behind_person=True,
                )
            )

    def _spawn_sparkles(
        self,
        width: int,
        height: int,
        palette: tuple[tuple[int, int, int], ...],
        count: int,
        behind_person: bool,
    ) -> None:
        for _ in range(count):
            self._particles.append(
                Particle(
                    kind=ParticleKind.SPARKLE,
                    x=random.uniform(width * 0.12, width * 0.88),
                    y=random.uniform(height * 0.35, height * 0.92),
                    vx=random.uniform(-24.0, 24.0),
                    vy=random.uniform(-195.0, -105.0),
                    size=random.uniform(10.0, 19.0),
                    color=random.choice(palette),
                    age=0.0,
                    lifetime=random.uniform(1.3, 2.2),
                    angle=random.uniform(0.0, math.tau),
                    angular_velocity=random.uniform(-3.0, 3.0),
                    behind_person=behind_person,
                )
            )

    def _draw_sprite_particle(
        self,
        frame: np.ndarray,
        sprite: SpriteData,
        particle: Particle,
        alpha: float,
        life_ratio: float,
        center_x: int | None = None,
        center_y: int | None = None,
    ) -> None:
        scale_pop = min(1.0, life_ratio / 0.16) if life_ratio < 0.16 else 1.0
        target_dim = max(18, int(particle.size * scale_pop))
        src_h, src_w = sprite.bgr.shape[:2]
        target_w = max(18, int(target_dim * (src_w / src_h)))
        target_h = target_dim

        resized_bgr = cv2.resize(sprite.bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        resized_alpha = cv2.resize(sprite.alpha, (target_w, target_h), interpolation=cv2.INTER_AREA) * alpha
        px = int(particle.x) if center_x is None else center_x
        py = int(particle.y) if center_y is None else center_y
        blend_patch(frame, resized_bgr, resized_alpha, px, py)

    def _draw_heart_sprite_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        sprite = self._sprite_factory.get_heart_sprite(particle.color)
        self._draw_sprite_particle(frame, sprite, particle, alpha, life_ratio)

    def _draw_thumbs_up_sprite_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        sprite = self._sprite_factory.get_thumb_sprite(1, particle.color)
        self._draw_sprite_particle(frame, sprite, particle, alpha, life_ratio)

    def _draw_thumbs_down_sprite_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        sprite = self._sprite_factory.get_thumb_sprite(-1, particle.color)
        self._draw_sprite_particle(frame, sprite, particle, alpha, life_ratio)

    def _draw_balloon_sprite_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        cx = int(particle.x)
        cy = int(particle.y)
        string_start_y = cy + int(particle.size * 0.34)
        string_points = []
        for idx in range(7):
            sy = string_start_y + idx * 8
            sx = cx + int(math.sin(particle.age * 5.5 + idx * 0.75 + particle.sway_phase) * 5.0)
            string_points.append((sx, sy))

        overlay = frame.copy()
        cv2.polylines(overlay, [np.array(string_points, dtype=np.int32)], False, (235, 235, 240), 2, cv2.LINE_AA)
        cv2.addWeighted(overlay, alpha * 0.7, frame, 1.0 - alpha * 0.7, 0.0, frame)

        sprite = self._sprite_factory.get_balloon_sprite(particle.color)
        self._draw_sprite_particle(frame, sprite, particle, alpha, life_ratio, cx, cy)

    def _draw_confetti_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        half_w = particle.size * 0.68
        shimmer = abs(math.cos(particle.angle * 1.6))
        half_h = particle.size * 0.36 * max(0.22, shimmer)
        patch_dim = max(18, int(particle.size * 2.5))
        patch_bgr = np.zeros((patch_dim, patch_dim, 3), dtype=np.uint8)
        patch_alpha = np.zeros((patch_dim, patch_dim), dtype=np.float32)

        center = patch_dim // 2
        cos_a = math.cos(particle.angle)
        sin_a = math.sin(particle.angle)
        corners = [(-half_w, -half_h), (half_w, -half_h), (half_w, half_h), (-half_w, half_h)]
        rotated = np.array(
            [(int(center + px * cos_a - py * sin_a), int(center + px * sin_a + py * cos_a)) for px, py in corners],
            dtype=np.int32,
        )
        bright_color = tuple(min(255, int(c + 95 * (1.0 - shimmer))) for c in particle.color)
        cv2.fillConvexPoly(patch_bgr, rotated, bright_color, cv2.LINE_AA)
        cv2.fillConvexPoly(patch_alpha, rotated, alpha, cv2.LINE_AA)
        blend_patch(frame, patch_bgr, patch_alpha, int(particle.x), int(particle.y))

    def _draw_firework_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        tail_x = int(particle.x - particle.vx * 0.09)
        tail_y = int(particle.y - particle.vy * 0.09)
        head_x = int(particle.x)
        head_y = int(particle.y)

        min_x = min(tail_x, head_x) - 14
        max_x = max(tail_x, head_x) + 14
        min_y = min(tail_y, head_y) - 14
        max_y = max(tail_y, head_y) + 14

        patch_w = max(28, max_x - min_x)
        patch_h = max(28, max_y - min_y)
        patch_bgr = np.zeros((patch_h, patch_w, 3), dtype=np.uint8)
        patch_alpha = np.zeros((patch_h, patch_w), dtype=np.float32)

        p1 = (tail_x - min_x, tail_y - min_y)
        p2 = (head_x - min_x, head_y - min_y)

        cv2.line(patch_bgr, p1, p2, particle.color, 4, cv2.LINE_AA)
        cv2.line(patch_alpha, p1, p2, alpha * 0.85, 4, cv2.LINE_AA)
        cv2.circle(patch_bgr, p2, max(2, int(particle.size * 0.75)), (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(patch_alpha, p2, max(2, int(particle.size * 0.75)), alpha, -1, cv2.LINE_AA)
        blend_patch(frame, patch_bgr, patch_alpha, (min_x + max_x) // 2, (min_y + max_y) // 2)

    def _draw_laser_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        sweep_angle = particle.angle + math.sin(self._party_clock * 3.0 + particle.sway_phase) * 0.25
        start_point = (int(particle.x), int(particle.y))
        end_x = int(particle.x + math.cos(sweep_angle) * particle.size)
        end_y = int(particle.y + math.sin(sweep_angle) * particle.size)
        end_point = (end_x, end_y)

        beam_layer = np.zeros_like(frame, dtype=np.uint8)
        glow_color = tuple(int(c * alpha * 0.42) for c in particle.color)
        core_color = tuple(int(215 * alpha) for _ in range(3))
        cv2.line(beam_layer, start_point, end_point, glow_color, 26, cv2.LINE_AA)
        cv2.line(beam_layer, start_point, end_point, tuple(int(c * alpha * 0.75) for c in particle.color), 9, cv2.LINE_AA)
        cv2.line(beam_layer, start_point, end_point, core_color, 3, cv2.LINE_AA)
        frame[:] = cv2.add(frame, beam_layer)

    def _draw_bokeh_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        radius = max(12, int(particle.size))
        patch_dim = radius * 3
        patch_bgr = np.zeros((patch_dim, patch_dim, 3), dtype=np.uint8)
        patch_alpha = np.zeros((patch_dim, patch_dim), dtype=np.float32)

        center = patch_dim // 2
        cv2.circle(patch_bgr, (center, center), radius, particle.color, -1, cv2.LINE_AA)
        cv2.circle(patch_alpha, (center, center), radius, alpha * 0.26, -1, cv2.LINE_AA)
        cv2.circle(patch_bgr, (center, center), radius, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.circle(patch_alpha, (center, center), radius, alpha * 0.18, 2, cv2.LINE_AA)

        patch_alpha = cv2.GaussianBlur(patch_alpha, (15, 15), 0)
        blend_patch(frame, patch_bgr, patch_alpha, int(particle.x), int(particle.y))

    def _draw_sparkle_particle(
        self,
        frame: np.ndarray,
        particle: Particle,
        alpha: float,
        life_ratio: float,
    ) -> None:
        radius = max(6, int(particle.size))
        patch_dim = radius * 3
        patch_bgr = np.zeros((patch_dim, patch_dim, 3), dtype=np.uint8)
        patch_alpha = np.zeros((patch_dim, patch_dim), dtype=np.float32)

        center = patch_dim // 2
        points = []
        for idx in range(8):
            angle = particle.angle + idx * math.pi / 4.0
            r = radius if idx % 2 == 0 else radius * 0.26
            points.append((int(center + math.cos(angle) * r), int(center + math.sin(angle) * r)))

        contour = np.array(points, dtype=np.int32)
        cv2.fillPoly(patch_bgr, [contour], particle.color, cv2.LINE_AA)
        cv2.fillPoly(patch_alpha, [contour], alpha, cv2.LINE_AA)
        blend_patch(frame, patch_bgr, patch_alpha, int(particle.x), int(particle.y))


class ReactionRenderer:
    def draw_hand_skeleton(self, frame: np.ndarray, hands_landmarks: list) -> None:
        height, width = frame.shape[:2]
        for landmarks in hands_landmarks:
            points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]
            for start_idx, end_idx in HAND_CONNECTIONS:
                cv2.line(frame, points[start_idx], points[end_idx], (180, 220, 255), 2, cv2.LINE_AA)
            for point in points:
                cv2.circle(frame, point, 4, (255, 255, 255), -1, cv2.LINE_AA)

    def draw_hud(
        self,
        frame: np.ndarray,
        detected_gesture: GestureType,
        hold_progress: float,
        active_label: str,
    ) -> None:
        height, _ = frame.shape[:2]
        panel_x, panel_y = 18, 18
        panel_w, panel_h = 330, 82

        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + panel_w, panel_y + panel_h), (20, 20, 26), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0.0, frame)

        cv2.putText(
            frame,
            f"Gesture: {detected_gesture.value}",
            (panel_x + 14, panel_y + 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        bar_x = panel_x + 14
        bar_y = panel_y + 46
        bar_w = panel_w - 28
        bar_h = 10
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (70, 70, 80), -1)
        fill_w = int(bar_w * hold_progress)
        if fill_w > 0:
            bar_color = (90, 235, 130) if hold_progress >= 1.0 else (70, 195, 255)
            cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_h), bar_color, -1)

        if active_label:
            cv2.putText(
                frame,
                f"Reaction: {active_label}",
                (panel_x + 14, panel_y + 73),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (150, 240, 200),
                1,
                cv2.LINE_AA,
            )

        cv2.putText(
            frame,
            "Press 'q' to quit",
            (18, height - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (235, 235, 235),
            2,
            cv2.LINE_AA,
        )


class ReactionApplication:
    def __init__(self, camera_index: int = 0) -> None:
        self._camera_index = camera_index
        self._hand_tracker = HandTracker(max_hands=MAX_HANDS)
        self._person_segmenter = PersonSegmenter()
        self._classifier = GestureClassifier()
        self._debouncer = GestureDebouncer()
        self._effect_system = ReactionEffectSystem()
        self._renderer = ReactionRenderer()
        self._last_reaction_label = ""

    def run(self) -> None:
        capture = cv2.VideoCapture(self._camera_index)
        if not capture.isOpened():
            self._close_resources()
            raise RuntimeError("Could not open primary webcam.")

        previous_time = time.monotonic()

        try:
            while True:
                success, raw_frame = capture.read()
                if not success:
                    break

                current_time = time.monotonic()
                dt = min(0.1, max(0.001, current_time - previous_time))
                previous_time = current_time

                mirrored_frame = cv2.flip(raw_frame, 1)
                rgb_frame = cv2.cvtColor(mirrored_frame, cv2.COLOR_BGR2RGB)

                hands_landmarks = self._hand_tracker.detect(rgb_frame)
                detected_gesture = self._classifier.classify(hands_landmarks)
                triggered_gesture, hold_progress = self._debouncer.update(detected_gesture, current_time)

                frame_height, frame_width = mirrored_frame.shape[:2]
                if triggered_gesture != GestureType.NONE:
                    self._last_reaction_label = triggered_gesture.value
                    self._effect_system.trigger(triggered_gesture, frame_width, frame_height)

                self._effect_system.update(dt, frame_width, frame_height)

                if self._effect_system.has_background_effects():
                    person_mask = self._person_segmenter.segment_person_mask(rgb_frame)
                    self._effect_system.render_background(mirrored_frame, person_mask)

                self._renderer.draw_hand_skeleton(mirrored_frame, hands_landmarks)
                self._effect_system.render_foreground(mirrored_frame)
                self._renderer.draw_hud(
                    mirrored_frame,
                    detected_gesture,
                    hold_progress,
                    self._last_reaction_label,
                )

                cv2.imshow("iPhone Hand Reactions", mirrored_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            capture.release()
            cv2.destroyAllWindows()
            self._close_resources()

    def _close_resources(self) -> None:
        self._hand_tracker.close()
        self._person_segmenter.close()


def main() -> None:
    app = ReactionApplication(camera_index=0)
    app.run()


if __name__ == "__main__":
    main()
