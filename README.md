# radio-bot

Talk into a walkie-talkie, and an AI answers back over the air.

<p align="center">
  <img src="docs/concept.svg" alt="You ask a question into handheld radio A. Radio B, plugged into a PC, receives it. The PC transcribes it with Whisper, waits for the end word « terminé », asks a model hosted by Groq, speaks the reply with Piper and transmits it back through radio B to radio A." width="100%">
</p>

A second radio sits next to the PC and listens. End your message with the word « terminé » ("over"): the PC transcribes what you said, sends it to the model, turns the reply into speech and transmits it back, with a start beep and a roger beep. Everything runs locally except the language model. The voice pipeline is in French (Whisper language, Piper voice and system prompt).

## Hardware

- Two Baofeng radios with a K1 (Kenwood 2-pin) accessory jack: A in your hand, B connected to the PC.
- A BTECH APRS-K1 PRO cable on B, plugged into the PC over USB-C. It shows up as a USB sound card and keys B as soon as it receives audio, so the radio's VOX stays off.

## Installation

```bash
git clone https://github.com/RoyerJu64/radio-bot.git && cd radio-bot
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m piper.download_voices --download-dir voices fr_FR-siwis-medium
```

The answers come from a model hosted by [Groq](https://console.groq.com): create an API key and put `GROQ_API_KEY=gsk_...` in a `.env` file next to the script (ignored by git), or export it. The default model is `openai/gpt-oss-120b`.

On an NVIDIA GPU, faster-whisper needs cuBLAS and cuDNN for CUDA 12. On Linux, the easiest way is `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`; the script loads them by itself. Without a GPU, it falls back to the `small` model on CPU.

## Getting started

1. **Radios**: A and B on the same 70 cm simplex frequency, narrow band, CTCSS/DCS off. On B: squelch 3-4, VOX off, beeps off.
2. **Audio devices**: `python radio_bot.py --list-devices`
3. **Transmit test**: `python radio_bot.py --test-tx --out-dev <n> --indicatif <CALLSIGN>`. Radio A should say "Test radio, un, deux, trois".
4. **Receive test**: `python radio_bot.py --source audio --in-dev <n> --dry`. Say « terminé » at the end; your sentence is printed.
   Use `--no-tx` instead of `--dry` to also get the answer, as text only.
5. **Full loop**: `python radio_bot.py --in-dev <n> --out-dev <n> --indicatif <CALLSIGN>`

Safety net: without an explicit `--out-dev`, the script refuses to transmit, since the cable keys the radio on any sound.

## End word

A message ends with « terminé », not with a pause. If reception is cut by a glitch or you stop to think, the chunks are kept and transcribed together until the end word is heard. If it was missed, just say « terminé » again within 15 s. Without it, nothing is sent to the model and nothing is transmitted.

This does not control the push-to-talk of the cable, which keys the radio on its own when it hears audio.

## Options

| Option | Purpose |
|---|---|
| `--mot-fin "à toi"` | end word (default « terminé »); `--mot-fin ''` goes back to ending on silence |
| `--attente-fin 15` | drop a message whose end word never came after this many seconds of silence |
| `--callsign robot` | only answer when this word is spoken |
| `--model openai/gpt-oss-20b`, `--effort` | another Groq model, reasoning effort (gpt-oss only) |
| `--whisper small` | without a GPU |
| `--vad-mode`, `--seuil-db` | speech detection: energy threshold (default) or Silero |
| `--silence-ms`, `--guard` | silence that closes a chunk, guard time after transmitting |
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
