# Live speech to BSL demo

A proof of concept that listens to a teacher and shows British Sign Language (BSL) signs, plus live captions, in a small window in the corner of their screen, so a deaf student can follow along.

**It's a prototype:** the signing is approximate and has not yet been reviewed by BSL users. See [Limitations](#limitations).

## How it works

```
Microphone -> Whisper (speech to text) -> match a script line / Claude (English to BSL gloss) -> sign clips -> overlay window
```

1. **Speech to text:** [faster-whisper](https://github.com/SYSTRAN/faster-whisper) transcribes the microphone locally, re-checking every 0.4 s while you speak.
2. **English to BSL gloss:** lines from the lesson script are matched as soon as their first words are heard, so signing starts mid-sentence. Anything off-script is sent to Claude, which rewrites it in BSL word order using only the signs available.
3. **Playback:** each sign is a short video clip from BSL SignBank, auto-trimmed, sped up and crossfaded into the next.
4. **Captions:** the transcript is shown live under the signer, so nothing is missed when a sign isn't available.

## Setup (Windows)

```
py -m pip install -r requirements.txt
py download_signs.py
```

Optional, for off-script sentences: get an API key from [console.anthropic.com](https://console.anthropic.com), then

```
setx ANTHROPIC_API_KEY "your-key"
```

and open a new terminal.

## Run

```
py sign_demo.py           # use the microphone
py sign_demo.py --type    # type sentences instead (for testing)
```

Press **Q** in the signing window to quit. Settings (speed, window size, caption lines, Whisper model and so on) are at the top of `sign_demo.py`, and the demo lesson script (an intro to gravity) is just below them.

## Limitations

- Signs are joined from dictionary clips, so BSL grammar carried by facial expression, use of space and sign modification is missing.
- The gloss (sign order) has not been checked by a BSL user.
- Clips come from different signers.
- Only ~40 signs are included, so off-script speech is partly signed and the captions cover the rest.

## Credits

Sign videos: [BSL SignBank](https://bslsignbank.ucl.ac.uk), University College London. The clips are not included in this repository.
