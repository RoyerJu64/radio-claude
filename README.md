# Talkie ↔ Claude

Parle dans un talkie-walkie, Claude répond dans le talkie.

```
Talkie A (main) ~~ondes 70 cm~~> Talkie B + câble APRS-K1 PRO (USB-C) --> PC
PC : VAD --> Whisper --> Claude --> Piper --> câble (PTT auto) --> B ~~ondes~~> A
```

## Matériel

- Deux talkies Baofeng à prise accessoire K1 (2 broches) : A dans la main, B relié au PC.
- Un câble BTECH APRS-K1 PRO sur B, branché en USB-C au PC. Il fait émettre B dès qu'il reçoit du son : pas de VOX sur la radio.

## Installation

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m piper.download_voices --download-dir voices fr_FR-siwis-medium
```

Pour Claude, deux possibilités :
- **Abonnement Claude** (Pro/Max) : il suffit que Claude Code (`claude`) soit installé et connecté. Le script passe par `claude -p` ; compter environ 2 s par réponse.
- **Clé API** : `export ANTHROPIC_API_KEY=sk-ant-...` (crédits prépayés sur console.anthropic.com). Un peu plus rapide, et l'effort est réglé directement.

Sur GPU NVIDIA, faster-whisper demande cuBLAS et cuDNN pour CUDA 12. Sous Linux, le plus simple : `pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"`, le script les charge tout seul. Sans GPU, il passe sur `small` en CPU.

## Mise en route

1. **Radios** : A et B sur la même fréquence simplex 70 cm, bande étroite, CTCSS/DCS désactivés. B : squelch 3-4, VOX désactivé, bips désactivés.
2. **Périphériques** : `python radio_claude.py --list-devices`
3. **Émission** : `python radio_claude.py --test-tx --out-dev <n> --indicatif F4XXX` — A doit dire « Test radio, un, deux, trois ».
4. **Réception** : `python radio_claude.py --source audio --in-dev <n> --dry` — ta phrase s'affiche.
   Avec `--no-tx` à la place de `--dry`, Claude répond aussi, en texte seulement.
5. **Boucle complète** : `python radio_claude.py --in-dev <n> --out-dev <n> --indicatif F4XXX`

## Options

| Option | Rôle |
|---|---|
| `--backend api\|claude-code` | forcer le backend Claude (défaut : api si une clé est définie) |
| `--callsign claude` | ne répond que si le mot est prononcé |
| `--model claude-sonnet-5-5` | réponses plus fines, un peu plus lentes |
| `--whisper small` | sans GPU |
| `--vad`, `--silence-ms`, `--guard` | seuil de parole, fin de message, garde après émission |
| `--ptt-port COM5` | PTT par la ligne RTS d'un adaptateur série, au lieu du VOX |
| `--source sdr --freq 446.00625` | réception par RTL-SDR (`rtl_fm`) |
| `--source fichier --file msg.wav` | rejoue un enregistrement, sans matériel |
| `--save-audio rx/`, `--tx-wav tx.wav` | enregistre les messages reçus et émis |
| `--lead-ms`, `--pause-ms`, `--gain` | bip d'amorce (PTT du câble) et niveau d'émission |
| `--indicatif F4XXX` | indicatif annoncé à la fin de chaque émission |

Chaque échange et ses latences sont ajoutés à `journal.jsonl`.

## Réglementation

Émission en bande radioamateur 70 cm, sous indicatif (`--indicatif`). Les UV-5R ne sont pas conformes PMR446 : ne jamais émettre sur 446 MHz avec.
