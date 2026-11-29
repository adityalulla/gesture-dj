"""
Gesture DJ — a real multi-gesture control surface for a live beat.

PRIMARY HAND (first hand detected):
  - Horizontal position (left <-> right) = scratch speed/direction.
    Dead center = needle held still. Right = forward (faster the
    further right). Left = backward/reverse (faster the further left).
  - Vertical position (up <-> down) = volume. Top = loud, bottom = quiet.
  - Pinch (thumb tip to index tip) = low-pass filter.
    Pinched closed = muffled/bassy. Open hand = full, bright sound.
  - Fist (curl index/middle/ring/pinky) = instant hard mute/freeze,
    like grabbing the record to stop it dead. Release to resume.

SECONDARY HAND (optional, second hand shown):
  - Vertical position = echo/delay amount. Top = heavy trailing echo,
    bottom = clean/no echo.
  - Pinch closed = stutter/glitch trigger - retriggers a short slice
    of the beat on repeat for as long as you hold the pinch.
  - Fist = cue reset - jumps playback back to the start of the loop
    the instant you make a fist (one-shot per fist, not continuous).

No hands visible = beat plays normally at 1x, full volume, no fx.

Everything reacts to WHERE your hand/fingers currently are, not how
fast you moved them, so it's instant with zero lag or guesswork.

Press 'q' in the video window to quit.
"""

import os
import time
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import sounddevice as sd

SR = 44100
MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")

# Hand landmark indices (mediapipe hand model, 21 points per hand).
WRIST = 0
THUMB_TIP = 4
INDEX_PIP, INDEX_TIP = 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_PIP, RING_TIP = 14, 16
PINKY_PIP, PINKY_TIP = 18, 20


def synth_loop():
    bpm = 120
    beat_dur = 60 / bpm
    beats_per_bar = 4
    bars = 2
    loop_dur = beat_dur * beats_per_bar * bars
    loop_len = int(SR * loop_dur)
    loop = np.zeros(loop_len, dtype=np.float32)

    def add(pos_sec, sound):
        start = int(pos_sec * SR) % loop_len
        end = start + len(sound)
        if end > loop_len:
            first = loop_len - start
            loop[start:loop_len] += sound[:first]
            loop[0:end - loop_len] += sound[first:]
        else:
            loop[start:end] += sound

    def kick():
        dur = 0.15
        t = np.linspace(0, dur, int(SR * dur), endpoint=False)
        freq = 150 * np.exp(-30 * t) + 40
        env = np.exp(-18 * t)
        phase = 2 * np.pi * np.cumsum(freq) / SR
        return (0.9 * np.sin(phase) * env).astype(np.float32)

    def hihat():
        dur = 0.05
        n = int(SR * dur)
        noise = np.random.uniform(-1, 1, n)
        env = np.exp(-60 * np.linspace(0, dur, n))
        return (0.25 * noise * env).astype(np.float32)

    def bass(freq):
        dur = 0.2
        n = int(SR * dur)
        t = np.linspace(0, dur, n, endpoint=False)
        env = np.exp(-8 * t)
        square = np.sign(np.sin(2 * np.pi * freq * t))
        sine = np.sin(2 * np.pi * freq * t)
        return (0.3 * (0.5 * square + 0.5 * sine) * env).astype(np.float32)

    bass_notes = [55, 55, 73, 65]
    for bar in range(bars):
        for beat in range(beats_per_bar):
            t0 = bar * beats_per_bar * beat_dur + beat * beat_dur
            if beat in (0, 2):
                add(t0, kick())
            add(t0, hihat())
            add(t0 + beat_dur / 2, hihat())
        add(bar * beats_per_bar * beat_dur, bass(bass_notes[bar % len(bass_notes)]))

    return np.clip(loop, -1, 1).astype(np.float32)


LOOP = synth_loop()
LOOP_LEN = len(LOOP)

DELAY_SEC = 0.35
DELAY_LEN = int(SR * DELAY_SEC)
delay_buffer = np.zeros(DELAY_LEN, dtype=np.float32)
delay_pos = 0

STUTTER_WINDOW = int(SR * 0.12)
stutter_phase = 0
was_stutter = False

lp_prev = 0.0

state = {
    "play_pos": 0.0,
    "speed": 1.0,
    "volume": 0.9,
    "echo": 0.0,
    "cutoff": 1.0,   # 1.0 = no filtering (bright), lower = muffled
    "stutter": False,
    "stutter_anchor": 0.0,
}


def audio_callback(outdata, frames, time_info, status):
    global delay_pos, stutter_phase, was_stutter, lp_prev

    speed = state["speed"]
    volume = state["volume"]
    echo = state["echo"]
    cutoff = state["cutoff"]
    start = state["play_pos"]

    if state["stutter"]:
        if not was_stutter:
            stutter_phase = 0
            state["stutter_anchor"] = start
        anchor = state["stutter_anchor"]
        positions = anchor + (stutter_phase + np.arange(frames)) % STUTTER_WINDOW
        stutter_phase = (stutter_phase + frames) % STUTTER_WINDOW
        was_stutter = True
    else:
        positions = start + np.arange(frames) * speed
        was_stutter = False

    idx0 = np.floor(positions).astype(np.int64) % LOOP_LEN
    idx1 = (idx0 + 1) % LOOP_LEN
    frac = (positions - np.floor(positions)).astype(np.float32)
    raw = LOOP[idx0] * (1 - frac) + LOOP[idx1] * frac

    # Simple one-pole low-pass filter, cutoff controlled by pinch gesture.
    alpha = max(0.03, cutoff)
    filtered = np.empty(frames, dtype=np.float32)
    prev = lp_prev
    for i in range(frames):
        prev = alpha * raw[i] + (1 - alpha) * prev
        filtered[i] = prev
    lp_prev = prev

    dry = filtered * volume

    delay_idx = (delay_pos + np.arange(frames)) % DELAY_LEN
    wet = delay_buffer[delay_idx]
    samples = dry + echo * 0.6 * wet
    delay_buffer[delay_idx] = dry + wet * 0.35
    delay_pos = (delay_pos + frames) % DELAY_LEN

    samples = np.clip(samples, -1.0, 1.0)
    outdata[:, 0] = samples
    outdata[:, 1] = samples

    if state["stutter"]:
        state["play_pos"] = state["stutter_anchor"] % LOOP_LEN
    else:
        state["play_pos"] = (positions[-1] + speed) % LOOP_LEN


def draw_hand(frame, landmarks, w, h):
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for conn in vision.HandLandmarksConnections.HAND_CONNECTIONS:
        cv2.line(frame, pts[conn.start], pts[conn.end], (0, 200, 0), 2)
    for p in pts:
        cv2.circle(frame, p, 3, (0, 255, 0), -1)
    return pts


def _dist(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def pinch_amount(hand):
    """0.0 = fully pinched closed, 1.0 = fully open."""
    hand_size = _dist(hand[WRIST], hand[MIDDLE_MCP]) or 1e-5
    d = _dist(hand[THUMB_TIP], hand[INDEX_TIP]) / hand_size
    return max(0.0, min(1.0, (d - 0.25) / (1.3 - 0.25)))


def is_fist(hand):
    pairs = [(INDEX_PIP, INDEX_TIP), (MIDDLE_PIP, MIDDLE_TIP),
             (RING_PIP, RING_TIP), (PINKY_PIP, PINKY_TIP)]
    curled = sum(1 for pip_i, tip_i in pairs if hand[tip_i].y > hand[pip_i].y)
    return curled >= 3


def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Missing model file: {MODEL_PATH}")
        print("Download it with:")
        print('  curl -L -o hand_landmarker.task "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"')
        return

    base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.6,
        running_mode=vision.RunningMode.VIDEO,
    )
    landmarker = vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    stream = sd.OutputStream(
        samplerate=SR, channels=2, callback=audio_callback, blocksize=512
    )
    stream.start()

    start_time = time.time()
    MAX_SPEED = 3.0
    prev_fist1 = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int((time.time() - start_time) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        target_speed = 1.0
        target_volume = 0.9
        target_echo = 0.0
        target_cutoff = 1.0
        target_stutter = False
        fist1 = False

        if result.hand_landmarks:
            hands_list = result.hand_landmarks
            for lm in hands_list:
                draw_hand(frame, lm, w, h)

            hand0 = hands_list[0]
            cx, cy = hand0[WRIST].x, hand0[WRIST].y

            target_speed = (cx - 0.5) * 2 * MAX_SPEED
            target_volume = max(0.0, min(1.0, 1.0 - cy))
            target_cutoff = pinch_amount(hand0)

            if is_fist(hand0):
                target_speed = 0.0
                state["volume"] = 0.0  # instant cut, no smoothing

            cv2.circle(frame, (int(cx * w), int(cy * h)), 12, (0, 165, 255), 2)

            if len(hands_list) > 1:
                hand1 = hands_list[1]
                ey = hand1[WRIST].y
                target_echo = max(0.0, min(1.0, 1.0 - ey))
                target_stutter = pinch_amount(hand1) < 0.3
                fist1 = is_fist(hand1)
                if fist1 and not prev_fist1:
                    state["play_pos"] = 0.0

        prev_fist1 = fist1

        state["speed"] = state["speed"] * 0.5 + target_speed * 0.5
        state["volume"] = state["volume"] * 0.6 + target_volume * 0.4
        state["echo"] = state["echo"] * 0.6 + target_echo * 0.4
        state["cutoff"] = state["cutoff"] * 0.6 + target_cutoff * 0.4
        state["stutter"] = target_stutter

        cv2.putText(
            frame, f"speed:{state['speed']:+.2f}x  vol:{int(state['volume']*100)}%  "
                   f"echo:{int(state['echo']*100)}%  filter:{int(state['cutoff']*100)}%",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
        )
        if state["stutter"]:
            cv2.putText(frame, "STUTTER", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.putText(
            frame,
            "hand1: x=speed/dir y=volume pinch=filter fist=mute | hand2: y=echo pinch=stutter fist=cue",
            (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1,
        )

        cv2.imshow("Gesture DJ", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    stream.stop()
    stream.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
