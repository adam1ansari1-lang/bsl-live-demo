"""
Speech -> BSL clips demo with live captions (no API key).

Setup (once):
    py -m pip install faster-whisper sounddevice numpy opencv-python

Run (from the folder that contains the signs/ folder):
    py sign_demo.py           listen to the microphone
    py sign_demo.py --type    type sentences instead (good for testing)

Press Q or Esc in the signing window to quit.
The first microphone run downloads the Whisper model (~150 MB).
"""

import argparse
import collections
import difflib
import os
import queue
import re
import sys
import threading
import time

import cv2
import numpy as np

# ---------------- Settings you might tweak ----------------
SIGNS_DIR = "signs"
WINDOW = "BSL"
WIN_W, WIN_H = 360, 270      # size of the signing window (pixels)
MARGIN_X, MARGIN_Y = 30, 90  # gap from the bottom-right corner of the screen
PLAYBACK_SPEED = 2.0         # 2.0 = clips play twice as fast
AUTO_TRIM = True             # cut the still "hands resting" bits off each clip
TRIM_SECONDS = 0.4           # used instead if AUTO_TRIM is False
CROSSFADE_FRAMES = 3         # blend between signs (0 = hard cut)
CATCHUP_SPEED = 1.7          # extra speed when the signing falls behind you
WHISPER_MODEL = "base.en"    # "tiny.en" is faster but mishears a lot
PAUSE_SECONDS = 0.7          # silence that ends a sentence
MIC_SENSITIVITY = 2.0        # lower = picks up quieter speech (try 1.5 if sentences get cut up)
LESSON_VOCAB = ("A science lesson about gravity. Gravity is a force, a push or a pull. "
                "The Earth, the Moon and the Sun. Float, ground, pen, floor.")
MATCH_THRESHOLD = 0.6        # how close speech must be to a script line (0-1)
STREAM_INTERVAL = 0.4        # re-check speech this often (s); below 0.4 can overload Whisper
MIN_START_WORDS = 2          # words needed before a line starts signing (1 is unreliable)
MAX_FILLER_WORDS = 2         # words allowed before a script line starts ("so", "um")
LIVE_THRESHOLD = 0.75        # how sure it must be before signing mid-sentence (0-1)
CAPTIONS = True              # show what you're saying as text under the signer
CAPTION_LINES = 2            # lines of caption text shown
CAPTION_CLEAR_SECONDS = 5    # clear the caption after this long without speech

USE_CLAUDE = True            # translate off-script sentences with Claude (needs API key)
CLAUDE_MODEL = "claude-haiku-5-5"  # fast and cheap; fine for short sentences

# ---------------- The lesson script and its BSL gloss ----------------
SCRIPT = [
    ("Good morning everyone", "GOOD MORNING EVERYONE"),
    ("Today we are learning about gravity", "TODAY GRAVITY WE LEARN"),
    ("Gravity is a force", "GRAVITY FORCE"),
    ("A force is a push or a pull", "FORCE? PUSH PULL"),
    ("Gravity pulls things down", "GRAVITY THING PULL DOWN"),
    ("If I drop my pen it falls to the floor", "IF ME PEN DROP, PEN FALL FLOOR"),
    ("Why? Because the Earth pulls it", "WHY? BECAUSE EARTH PULL"),
    ("The Earth is very big so its pull is strong", "EARTH VERY BIG, PULL STRONG"),
    ("The Moon is smaller so its pull is weaker", "MOON SMALL, PULL WEAK"),
    ("Gravity keeps the Moon going around the Earth and the Earth around the Sun",
     "GRAVITY KEEP MOON GO AROUND EARTH, EARTH GO AROUND SUN"),
    ("Without gravity we would float away", "WITHOUT GRAVITY WE FLOAT"),
    ("So remember gravity is a pull", "REMEMBER GRAVITY PULL"),
    ("Big things pull more", "THING BIG, PULL STRONG"),
    ("Gravity keeps us on the ground", "GRAVITY KEEP WE GROUND"),
    ("Any questions", "QUESTION?"),
]

# A sign whose clip has a different file name
CLIP_ALIASES = {"GRAVITY": "PULL DOWN"}

# Used only when a sentence isn't in the script: English word -> sign
WORD_TO_SIGN = {
    "i": "ME", "my": "ME", "us": "WE", "pulls": "PULL", "pulling": "PULL",
    "falls": "FALL", "things": "THING", "keeps": "KEEP", "going": "GO",
    "learning": "LEARN", "smaller": "SMALL", "weaker": "WEAK",
    "questions": "QUESTION", "stronger": "STRONG", "bigger": "BIG",
}


# ---------------- Live caption (shared between listener and window) ----------------
_caption = {"text": "", "time": 0.0}


def set_caption(text):
    _caption["text"], _caption["time"] = text.strip(), time.perf_counter()


def current_caption():
    if time.perf_counter() - _caption["time"] > CAPTION_CLEAR_SECONDS:
        return ""
    return _caption["text"]


# ---------------- Text -> signs ----------------
def normalise(text):
    text = re.sub(r"[^a-z' ]+", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def clip_path(sign):
    name = CLIP_ALIASES.get(sign, sign)
    return os.path.join(SIGNS_DIR, name + ".mp4")


def gloss_tokens(gloss):
    return re.findall(r"[A-Z]+", gloss)


SCRIPT_NORM = [(normalise(eng), gloss) for eng, gloss in SCRIPT]


def sentence_to_signs(sentence):
    """Returns (list of signs, how it was matched)."""
    norm = normalise(sentence)
    if not norm:
        return [], "empty"

    best_gloss, best_score = None, 0.0
    for eng, gloss in SCRIPT_NORM:
        score = difflib.SequenceMatcher(None, norm, eng).ratio()
        if score > best_score:
            best_gloss, best_score = gloss, score

    if best_score >= MATCH_THRESHOLD:
        return gloss_tokens(best_gloss), f"script match {best_score:.0%}"

    # Not in the script: sign the individual words we have clips for
    signs = []
    for word in norm.split():
        sign = WORD_TO_SIGN.get(word, word.upper())
        if os.path.exists(clip_path(sign)):
            signs.append(sign)
    return signs, f"word-by-word (best script match only {best_score:.0%})"


def handle_text(text, sign_queue):
    print(f"\nHeard: {text}")
    for sentence in re.split(r"(?<=[.?!])\s+", text):
        signs, how = sentence_to_signs(sentence)
        if how.startswith("word-by-word"):
            translate_off_script(sentence, sign_queue)
            continue
        if signs:
            print(f"  -> {' '.join(signs)}   [{how}]")
            sign_queue.put((sentence, signs))
        else:
            print(f"  -> (no signs)   [{how}]")


# ---------------- Claude: off-script sentences -> gloss ----------------
_claude = None


def available_signs():
    signs = {os.path.splitext(f)[0] for f in os.listdir(SIGNS_DIR) if f.endswith(".mp4")}
    signs |= {s for s, clip in CLIP_ALIASES.items() if clip in signs}
    signs.discard("PULL DOWN")  # only used as the GRAVITY clip
    return sorted(signs)


def setup_claude():
    global _claude
    if not USE_CLAUDE:
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Claude: off (no ANTHROPIC_API_KEY found) - off-script lines use word-by-word")
        return
    try:
        import anthropic
    except ImportError:
        print("Claude: off - run  py -m pip install anthropic")
        return
    _claude = anthropic.Anthropic()
    print(f"Claude: on ({CLAUDE_MODEL})")


def claude_to_signs(sentence):
    """Ask Claude for BSL gloss using only signs we have clips for."""
    signs = available_signs()
    system = (
        "You translate English spoken by a teacher in a classroom into British Sign Language "
        "gloss for a signing video. Use BSL word order (topic first, time words first, "
        "question words at the end). You may ONLY use signs from this list: "
        + ", ".join(signs)
        + ". Drop words that have no sign in the list; keep the meaning as well as you can. "
        "Reply with only the signs, in capitals, separated by spaces. "
        "If nothing in the list fits, reply NONE."
    )
    t = time.perf_counter()
    msg = _claude.messages.create(model=CLAUDE_MODEL, max_tokens=60, system=system,
                                  messages=[{"role": "user", "content": sentence}])
    reply = msg.content[0].text.strip().upper()
    allowed = set(signs)
    out = [w for w in re.findall(r"[A-Z]+", reply) if w in allowed]
    return out, time.perf_counter() - t


def translate_off_script(text, sign_queue):
    """Claude in the background (so listening never stops); word-by-word without it."""
    if _claude is None:
        signs, how = sentence_to_signs(text)
        if signs:
            print(f"  -> {' '.join(signs)}   [{how}]")
            sign_queue.put((text, signs))
        else:
            print(f"  -> (no signs)   [{how}]")
        return

    def work():
        try:
            signs, secs = claude_to_signs(text)
        except Exception as e:
            print(f"  (Claude error: {e}) - using word-by-word")
            signs, secs = sentence_to_signs(text)[0], 0
        if signs:
            print(f"  -> {' '.join(signs)}   [Claude, {secs:.1f}s] for: {text}")
            sign_queue.put((text, signs))
        else:
            print(f"  -> (no signs)   [Claude found none] for: {text}")

    threading.Thread(target=work, daemon=True).start()


# ---------------- Live matching (signs start while you're still talking) ----------------
class LiveMatcher:
    """Watches the growing transcript and starts a script line's signs as soon as
    its first few words are recognised. Expects the lesson roughly in script order."""

    def __init__(self, sign_queue):
        self.q = sign_queue
        self.cursor = 0  # index of the script line we expect next
        self.lines = [(normalise(eng).split(), gloss, eng) for eng, gloss in SCRIPT]
        self.new_utterance()

    def new_utterance(self):
        self.consumed = 0          # words of this utterance already used up
        self.committed_any = False

    def feed(self, text, final):
        words = normalise(text).split()
        if final and not self.committed_any and words:
            # Nothing started mid-sentence: compare the whole sentence with every line
            whole = " ".join(words)
            scores = [(difflib.SequenceMatcher(None, whole, " ".join(lw)).ratio(), i)
                      for i, (lw, _, _) in enumerate(self.lines)]
            score, idx = max(scores)
            if score >= MATCH_THRESHOLD:
                _, gloss, eng = self.lines[idx]
                signs = gloss_tokens(gloss)
                print(f"  -> {' '.join(signs)}   [line {idx + 1}: \"{eng}\", {score:.0%}, end of sentence]")
                self.q.put((eng, signs))
                self.cursor, self.committed_any = idx + 1, True
                return
        while True:
            hit = self._find(words, final)
            if not hit:
                break
            idx, end, score = hit
            _, gloss, eng = self.lines[idx]
            signs = gloss_tokens(gloss)
            when = "end of sentence" if final else "while talking"
            print(f"  -> {' '.join(signs)}   [line {idx + 1}: \"{eng}\", {score:.0%}, {when}]")
            self.q.put((eng, signs))
            self.cursor, self.consumed, self.committed_any = idx + 1, end, True

        if final and not self.committed_any and words:
            translate_off_script(text, self.q)

    def _best_start(self, words, idx, need=None):
        """Best place where script line idx starts. A line must start near the
        beginning of what's left (up to MAX_FILLER_WORDS like "so", "um" first)."""
        line_words = self.lines[idx][0]
        if need is None:
            need = min(MIN_START_WORDS, len(line_words))
        best = None
        last_start = min(len(words), self.consumed + MAX_FILLER_WORDS + 1)
        for s in range(self.consumed, last_start):
            k = min(len(words) - s, len(line_words))
            if k < need:
                break
            score = difflib.SequenceMatcher(
                None, " ".join(words[s:s + k]), " ".join(line_words[:k])).ratio()
            if best is None or score > best[2]:
                # skip the whole line, even the words not heard yet
                best = (idx, s + len(line_words), score)
        return best

    def _find(self, words, final):
        # First look at the next few lines in the script
        for idx in range(self.cursor, min(self.cursor + 3, len(self.lines))):
            hit = self._best_start(words, idx)
            if hit and hit[2] >= LIVE_THRESHOLD:
                return hit
        # At the end of a sentence, also allow jumping anywhere in the script
        if final:
            # jumping out of order needs most of the line, not just its first words
            hits = [h for h in (self._best_start(words, i, need=max(2, int(0.6 * len(lw))))
                                for i, (lw, _, _) in enumerate(self.lines)) if h]
            if hits:
                best = max(hits, key=lambda h: h[2])
                if best[2] >= max(LIVE_THRESHOLD, 0.85):
                    return best
        return None


# ---------------- Input: microphone + Whisper ----------------
def mic_loop(sign_queue):
    import sounddevice as sd
    from faster_whisper import WhisperModel

    print(f"Loading Whisper model '{WHISPER_MODEL}' (first run downloads it)...")
    model = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
    matcher = LiveMatcher(sign_queue)

    sr, block_s = 16000, 0.1
    audio_q = queue.Queue()

    def callback(indata, frames, time_info, status):
        audio_q.put(indata[:, 0].copy())

    def transcribe(audio):
        segments, _ = model.transcribe(audio, language="en", beam_size=1,
                                       without_timestamps=True,
                                       condition_on_previous_text=False,
                                       initial_prompt=LESSON_VOCAB)
        return " ".join(s.text for s in segments).strip()

    with sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                        blocksize=int(sr * block_s), callback=callback):
        print("Measuring background noise - stay quiet for 1 second...")
        noise = np.mean([np.sqrt(np.mean(audio_q.get() ** 2)) for _ in range(10)])
        threshold = max(0.004, noise * MIC_SENSITIVITY)
        print("Listening. Start teaching!\n")

        pre_roll = collections.deque(maxlen=5)  # keeps the start of words
        buf, speaking, silent, last_check = [], False, 0.0, 0.0

        while True:
            block = audio_q.get()
            loud = np.sqrt(np.mean(block ** 2)) > threshold

            if not speaking:
                pre_roll.append(block)
                if loud:
                    speaking, silent, last_check = True, 0.0, 0.0
                    buf = list(pre_roll)
                    matcher.new_utterance()
                continue

            buf.append(block)
            silent = 0.0 if loud else silent + block_s
            length = len(buf) * block_s

            # End of sentence: final transcript
            if silent >= PAUSE_SECONDS or length > 15:
                audio = np.concatenate(buf)
                buf, speaking = [], False
                pre_roll.clear()
                if len(audio) >= sr * 0.4:
                    text = transcribe(audio)
                    if text:
                        set_caption(text)
                        print(f"\nHeard: {text}")
                        matcher.feed(text, final=True)
                continue

            # Still talking: check what's been said so far
            if length - last_check >= STREAM_INTERVAL:
                last_check = length
                text = transcribe(np.concatenate(buf))
                if text:
                    set_caption(text)
                    matcher.feed(text, final=False)


# ---------------- Input: typing (for testing) ----------------
def type_loop(sign_queue):
    print("Type a sentence and press Enter (Ctrl+C to stop):")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            os._exit(0)
        set_caption(text)
        handle_text(text, sign_queue)


# ---------------- Output: overlay window ----------------
def screen_size():
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1920, 1080


def fit(frame):
    """Resize a frame to fit the window, keeping its shape (black bars)."""
    h, w = frame.shape[:2]
    scale = min(WIN_W / w, WIN_H / h)
    nw, nh = int(w * scale), int(h * scale)
    canvas = np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)
    x, y = (WIN_W - nw) // 2, (WIN_H - nh) // 2
    canvas[y:y + nh, x:x + nw] = cv2.resize(frame, (nw, nh))
    return canvas


CAP_H = 14 + 26 * CAPTION_LINES if CAPTIONS else 0
FONT = cv2.FONT_HERSHEY_SIMPLEX


def caption(frame, text):
    """Small sign-name label in the top-left corner of the video."""
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.5, 1)
    cv2.rectangle(frame, (0, 0), (tw + 12, th + 12), (0, 0, 0), -1)
    cv2.putText(frame, text, (6, th + 6), FONT, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def wrap(text, width, scale):
    lines, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if cv2.getTextSize(trial, FONT, scale, 1)[0][0] <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def add_caption_panel(frame):
    if not CAPTIONS:
        return frame
    panel = np.zeros((CAP_H, WIN_W, 3), dtype=np.uint8)
    lines = wrap(current_caption(), WIN_W - 20, 0.6)[-CAPTION_LINES:]
    for i, line in enumerate(lines):
        cv2.putText(panel, line, (10, 30 + 26 * i), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([frame, panel])


def show(frame, wait_ms):
    cv2.imshow(WINDOW, add_caption_panel(frame))
    key = cv2.waitKey(max(1, int(wait_ms))) & 0xFF
    if key in (ord("q"), 27):
        cv2.destroyAllWindows()
        os._exit(0)


_clip_cache = {}


def trim_range(frames, fps):
    """Pick the part of a clip where the hands are actually moving."""
    n = len(frames)
    keep_min = max(1, int(0.3 * fps))
    s, e = 0, n
    if AUTO_TRIM and n > 3:
        small = [cv2.cvtColor(cv2.resize(f, (64, 48)), cv2.COLOR_BGR2GRAY).astype(np.int16)
                 for f in frames]
        motion = [0.0] + [float(np.mean(np.abs(small[i] - small[i - 1]))) for i in range(1, n)]
        peak = max(motion)
        if peak > 0:
            moving = [i for i, m in enumerate(motion) if m > peak * 0.15]
            s, e = max(0, moving[0] - 1), min(n, moving[-1] + 1)
    elif not AUTO_TRIM:
        t = int(TRIM_SECONDS * fps)
        s, e = t, n - t
    if e - s < keep_min:
        mid = (s + e) // 2
        s = max(0, min(mid - keep_min // 2, n - keep_min))
        e = min(n, s + keep_min)
    return s, e


def load_clip(sign):
    """Decode, resize and trim a clip once, then keep it in memory."""
    if sign in _clip_cache:
        return _clip_cache[sign]
    cap = cv2.VideoCapture(clip_path(sign))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25 if cap.isOpened() else 25
    frames = []
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(fit(frame))
    cap.release()
    if not frames:
        _clip_cache[sign] = None
        return None
    s, e = trim_range(frames, fps)
    step = max(1, int(PLAYBACK_SPEED))  # at 2x, keep every 2nd frame
    clip = (frames[s:e][::step], fps * PLAYBACK_SPEED / step)
    _clip_cache[sign] = clip
    return clip


def play_sign(sign, prev_frame, catch_up):
    clip = load_clip(sign)
    if not clip:
        print(f"  (missing clip: {clip_path(sign)})")
        return prev_frame
    frames, fps = clip
    frame_time = 1.0 / (fps * (CATCHUP_SPEED if catch_up else 1.0))
    t0 = time.perf_counter()
    for i, frame in enumerate(frames):
        due = t0 + (i + 1) * frame_time
        now = time.perf_counter()
        if now > due + frame_time and i < len(frames) - 1:
            continue  # running behind: drop this frame
        if prev_frame is not None and i < CROSSFADE_FRAMES:
            a = (i + 1) / (CROSSFADE_FRAMES + 1)
            frame = cv2.addWeighted(prev_frame, 1 - a, frame, a, 0)
        show(caption(frame.copy(), sign), (due - now) * 1000)
    return frames[-1]


def run_player(sign_queue):
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, WIN_W, WIN_H + CAP_H)
    sw, sh = screen_size()
    cv2.moveWindow(WINDOW, sw - WIN_W - MARGIN_X, sh - WIN_H - CAP_H - MARGIN_Y)
    try:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_TOPMOST, 1)
    except Exception:
        pass

    idle = caption(np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8), "Listening...")
    last = None  # last frame shown, held on screen between sentences
    while True:
        try:
            _, signs = sign_queue.get(timeout=0.05)
        except queue.Empty:
            show(last if last is not None else idle, 30)
            continue
        for sign in signs:
            last = play_sign(sign, last, catch_up=not sign_queue.empty())


def preload_clips():
    needed = {s for _, gloss in SCRIPT for s in gloss_tokens(gloss)}
    needed |= {os.path.splitext(f)[0] for f in os.listdir(SIGNS_DIR) if f.endswith(".mp4")}
    for sign in sorted(needed):
        load_clip(sign)
    print(f"(clips ready: {sum(1 for c in _clip_cache.values() if c)})")


# ---------------- Start-up ----------------
def check_clips():
    needed = {s for _, gloss in SCRIPT for s in gloss_tokens(gloss)}
    missing = sorted(s for s in needed if not os.path.exists(clip_path(s)))
    if missing:
        print("Warning - no clip for:", ", ".join(missing))
    else:
        print(f"All {len(needed)} script signs have clips.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", action="store_true", help="type instead of speaking")
    args = parser.parse_args()

    if not os.path.isdir(SIGNS_DIR):
        sys.exit(f"Can't find the '{SIGNS_DIR}' folder. Run this from the folder that contains it.")
    check_clips()

    setup_claude()
    print("Preparing clips...")
    preload_clips()
    sign_queue = queue.Queue()
    source = type_loop if args.type else mic_loop
    threading.Thread(target=source, args=(sign_queue,), daemon=True).start()
    run_player(sign_queue)  # the window must run on the main thread


if __name__ == "__main__":
    main()
