# Talkie ↔ Claude

Talk into a walkie-talkie, and Claude answers back over the air.

<p align="center">
  <img src="docs/concept.svg" alt="You ask a question into handheld radio A. Radio B, plugged into a PC, receives it. The PC detects the end of the message, transcribes it with Whisper, asks Claude, speaks the reply with Piper and transmits it back through radio B to radio A, about 3.5 seconds after you stop talking." width="100%">
</p>

A second radio sits next to the PC and listens. When you release push-to-talk, the PC transcribes what you said, sends it to Claude, turns the reply into speech and transmits it back, with a start beep and a roger beep. Everything runs locally except Claude. The voice pipeline is in French (Whisper language, Piper voice and system prompt).

## Hardware

- Two Baofeng radios with a K1 (Kenwood 2-pin) accessory jack: A in your hand, B connected to the PC.
- A BTECH APRS-K1 PRO cable on B, plugged into the PC over USB-C. It shows up as a USB sound card and keys B as soon as it receives audio, so the radio's VOX stays off.

## Installation

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m piper.download_voices --download-dir voices fr_FR-siwis-medium
```

Two ways to reach Claude:
- **Claude subscription** (Pro/Max): just have Claude Code (`claude`) installed and logged in. The script calls `claude -p`; expect about 2 s per answer.
- **API key**: `export ANTHROPIC_API_KEY=sk-ant-...` (prepaid credits on console.anthropic.com). A bit faster, and the effort level is set directly.

On an NVIDIA GPU, faster-whisper needs cuBLAS and cuDNN for CUDA 12. On Linux, the easiest way is `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`; the script loads them by itself. Without a GPU, it falls back to the `small` model on CPU.

## Getting started

1. **Radios**: A and B on the same 70 cm simplex frequency, narrow band, CTCSS/DCS off. On B: squelch 3-4, VOX off, beeps off.
2. **Audio devices**: `python radio_claude.py --list-devices`
3. **Transmit test**: `python radio_claude.py --test-tx --out-dev <n> --indicatif <CALLSIGN>`. Radio A should say "Test radio, un, deux, trois".
4. **Receive test**: `python radio_claude.py --source audio --in-dev <n> --dry`. Your sentence is printed.
   Use `--no-tx` instead of `--dry` to also get Claude's answer, as text only.
5. **Full loop**: `python radio_claude.py --in-dev <n> --out-dev <n> --indicatif <CALLSIGN>`

Safety net: without an explicit `--out-dev`, the script refuses to transmit, since the cable keys the radio on any sound.

## Options

| Option | Purpose |
|---|---|
| `--backend api\|claude-code` | force the Claude backend (default: api if a key is set) |
| `--callsign claude` | only answer when this word is spoken |
| `--model claude-sonnet-5-5` | finer answers, a bit slower |
| `--whisper small` | without a GPU |
| `--vad-mode`, `--seuil-db` | speech detection: energy threshold (default) or Silero |
| `--silence-ms`, `--guard` | end-of-message silence, guard time after transmitting |
| `--ptt-port COM5` | PTT through the RTS line of a serial adapter |
| `--source sdr --freq <MHz>` | receive with an RTL-SDR (`rtl_fm`) |
| `--source fichier --file msg.wav` | replay a recording, no hardware needed |
| `--save-audio rx/`, `--tx-wav tx.wav` | record received and transmitted messages |
| `--lead-ms`, `--pause-ms`, `--gain`, `--compression` | start beep (for the cable's PTT) and transmit level |
| `--vumetre` | live input level and speech detection |
| `--indicatif <CALLSIGN>` | callsign announced at the end of each transmission |

Each exchange and its latencies are appended to `journal.jsonl`.

## Regulations

Transmit only on the 70 cm amateur band, with a licence and your callsign (`--indicatif`). The UV-5R is not PMR446 compliant: never transmit on 446 MHz with it. Receiving is fine.
