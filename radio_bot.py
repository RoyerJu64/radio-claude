#!/usr/bin/env python3
"""radio-bot : réception radio, VAD, Whisper, LLM (Groq), Piper, émission.

Chaîne : carte son (ou rtl_fm, ou fichier WAV) -> rééchantillonnage 16 kHz
-> détection de parole -> faster-whisper -> API Groq -> Piper -> carte son.
Un message se termine par un mot de fin (« terminé »), pas par un simple silence.
Demi-duplex : l'écoute est coupée pendant le traitement et l'émission, plus une garde.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

log = logging.getLogger("radio")

SR = 16000          # fréquence de travail VAD / Whisper
TRAME = 512         # 32 ms à 16 kHz, taille imposée par Silero
CONTEXTE = 64       # échantillons de contexte attendus par Silero v5/v6
ICI = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Utilitaires
# --------------------------------------------------------------------------

def sans_accents(texte: str) -> str:
    """Minuscules sans accents, pour les comparaisons."""
    nfd = unicodedata.normalize("NFD", texte.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def charger_env(chemin: Path) -> None:
    """Lit un fichier .env (CLE=valeur). Une variable déjà définie garde la priorité."""
    if not chemin.exists():
        return
    for ligne in chemin.read_text(encoding="utf-8").splitlines():
        cle, egal, valeur = ligne.strip().removeprefix("export ").partition("=")
        if egal and not cle.startswith("#"):
            os.environ.setdefault(cle.strip(), valeur.strip().strip("\"'"))


def peripherique(valeur: Optional[str]) -> Optional[int | str]:
    """Index numérique ou sous-chaîne du nom, comme l'accepte sounddevice."""
    if valeur is None:
        return None
    return int(valeur) if valeur.isdigit() else valeur


def ecrire_wav(chemin: Path, audio: np.ndarray, sr: int) -> None:
    from scipy.io import wavfile
    chemin.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(chemin), sr, (np.clip(audio, -1, 1) * 32767).astype(np.int16))


class Reechantillonneur:
    """Rééchantillonnage en flux vers 16 kHz : passe-bas FIR à état, puis interpolation.

    Sert quand la carte son refuse 16 kHz (fréquent sous Windows MME).
    Pour un rapport entier (48 k -> 16 k) cela revient à une décimation exacte.
    """

    def __init__(self, sr_in: int, sr_out: int = SR) -> None:
        self.sr_in, self.sr_out = sr_in, sr_out
        self.identite = sr_in == sr_out
        if not self.identite:
            from scipy.signal import firwin
            self.b = firwin(101, 0.9 * (sr_out / 2), fs=sr_in).astype(np.float32)
            self.pas = sr_in / sr_out
        self.reset()

    def reset(self) -> None:
        if not self.identite:
            self.zi = np.zeros(len(self.b) - 1, dtype=np.float32)
            self.prec = np.float32(0.0)   # dernier échantillon filtré du bloc précédent
            self.pos = 1.0                # position fractionnaire du prochain échantillon de sortie

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.identite or len(x) == 0:
            return x
        from scipy.signal import lfilter
        y, self.zi = lfilter(self.b, 1.0, x, zi=self.zi)
        ext = np.concatenate(([self.prec], y)).astype(np.float32)
        dernier = len(ext) - 1
        if self.pos > dernier:
            self.pos -= dernier
            self.prec = ext[-1]
            return np.zeros(0, dtype=np.float32)
        n = int(math.floor((dernier - self.pos) / self.pas)) + 1
        idx = self.pos + self.pas * np.arange(n)
        sortie = np.interp(idx, np.arange(len(ext)), ext).astype(np.float32)
        self.pos = self.pos + n * self.pas - dernier
        self.prec = ext[-1]
        return sortie


# --------------------------------------------------------------------------
# Sources audio
# --------------------------------------------------------------------------

class Source:
    """Produit des blocs float32 mono à 16 kHz. `muet` coupe l'écoute (demi-duplex)."""

    temps_reel = True

    def __init__(self) -> None:
        self.muet = threading.Event()
        self.file: "queue.Queue[np.ndarray]" = queue.Queue()
        self.reech = Reechantillonneur(SR)

    def blocs(self) -> Iterator[np.ndarray]:
        while True:
            try:
                bloc = self.file.get(timeout=0.5)
            except queue.Empty:
                continue
            yield self.reech(bloc)

    def vider(self) -> None:
        """Jette ce qui a été capté pendant le traitement et l'émission."""
        try:
            while True:
                self.file.get_nowait()
        except queue.Empty:
            pass
        self.reech.reset()

    def fermer(self) -> None:
        pass


class SourceAudio(Source):
    def __init__(self, dev: Optional[int | str]) -> None:
        super().__init__()
        import sounddevice as sd
        info = sd.query_devices(dev, "input")
        log.info("Entrée : %s (%d canaux, %d Hz natif)",
                 info["name"], info["max_input_channels"], info["default_samplerate"])
        # 16 kHz direct si possible, sinon fréquence native puis rééchantillonnage.
        essais = [SR, int(info["default_samplerate"])]
        derniere_erreur: Exception | None = None
        for sr in dict.fromkeys(essais):
            try:
                self.flux = sd.InputStream(device=dev, samplerate=sr, channels=1,
                                           dtype="float32", blocksize=0,
                                           callback=self._rappel)
                self.flux.start()
                self.reech = Reechantillonneur(sr)
                log.info("Capture ouverte à %d Hz%s", sr,
                         "" if sr == SR else " (rééchantillonnage vers 16 kHz)")
                return
            except Exception as e:  # sd.PortAudioError, ValueError selon l'hôte
                derniere_erreur = e
                log.warning("Capture à %d Hz impossible : %s", sr, e)
        raise RuntimeError(f"Impossible d'ouvrir l'entrée audio : {derniere_erreur}")

    def _rappel(self, indata, frames, temps, status) -> None:  # thread PortAudio
        if status:
            log.debug("Statut capture : %s", status)
        if not self.muet.is_set():
            self.file.put(indata[:, 0].copy())

    def fermer(self) -> None:
        self.flux.stop()
        self.flux.close()


class SourceSDR(Source):
    """Réception par RTL-SDR via rtl_fm (sortie s16le mono 16 kHz)."""

    def __init__(self, freq_mhz: float, gain: Optional[float]) -> None:
        super().__init__()
        cmd = ["rtl_fm", "-f", f"{freq_mhz}M", "-M", "fm", "-s", str(SR), "-E", "deemp"]
        if gain is not None:
            cmd += ["-g", str(gain)]
        cmd.append("-")
        log.info("Lancement : %s", " ".join(cmd))
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        threading.Thread(target=self._lire, daemon=True).start()

    def _lire(self) -> None:
        assert self.proc.stdout is not None
        while True:
            brut = self.proc.stdout.read(TRAME * 2 * 4)
            if not brut:
                log.error("rtl_fm s'est arrêté")
                return
            if not self.muet.is_set():
                self.file.put(np.frombuffer(brut, dtype=np.int16).astype(np.float32) / 32768)

    def fermer(self) -> None:
        self.proc.terminate()


class SourceFichier(Source):
    """Rejoue un WAV à pleine vitesse : tests hors matériel, enregistrements de référence."""

    temps_reel = False

    def __init__(self, chemin: str, silence_fin_s: float) -> None:
        super().__init__()
        from scipy.io import wavfile
        sr, data = wavfile.read(chemin)
        if data.ndim > 1:
            data = data[:, 0]
        if data.dtype.kind == "i":
            data = data.astype(np.float32) / np.iinfo(data.dtype).max
        elif data.dtype.kind == "u":
            data = (data.astype(np.float32) - 128) / 128
        # Silence final pour clore le dernier segment.
        self.audio = np.concatenate([data.astype(np.float32),
                                     np.zeros(int(sr * silence_fin_s), np.float32)])
        self.reech = Reechantillonneur(sr)
        log.info("Fichier : %s (%.1f s, %d Hz)", chemin, len(data) / sr, sr)

    def blocs(self) -> Iterator[np.ndarray]:
        for i in range(0, len(self.audio), 4096):
            yield self.reech(self.audio[i:i + 4096])


# --------------------------------------------------------------------------
# VAD et découpe
# --------------------------------------------------------------------------

class DetecteurParole:
    """Silero VAD en flux, avec le modèle ONNX livré par faster-whisper (pas de torch)."""

    def __init__(self) -> None:
        import onnxruntime
        import faster_whisper
        chemin = Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"
        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            str(chemin), providers=["CPUExecutionProvider"], sess_options=opts)
        self.reset_states()

    def reset_states(self) -> None:
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros((1, 1, 128), np.float32)
        self.contexte = np.zeros(CONTEXTE, np.float32)

    def __call__(self, trame: np.ndarray) -> float:
        entree = np.concatenate([self.contexte, trame])[None, :].astype(np.float32)
        prob, self.h, self.c = self.session.run(
            None, {"input": entree, "h": self.h, "c": self.c})
        self.contexte = trame[-CONTEXTE:]
        return float(prob.ravel()[0])


class DetecteurEnergie:
    """Parole = trame au-dessus d'un seuil en dBFS. Adapté à la radio : le squelch de B
    met le silence vers -69 dBFS et la parole vers -30 dBFS, alors que Silero ne
    dépasse pas 0,37 sur de la voix FM bande étroite (mesuré le 2026-12-24)."""

    def __init__(self, seuil_db: float) -> None:
        self.seuil_db = seuil_db

    def reset_states(self) -> None:
        pass

    def __call__(self, trame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(trame ** 2)))
        return 1.0 if 20 * math.log10(max(rms, 1e-9)) > self.seuil_db else 0.0


def creer_detecteur(args: argparse.Namespace) -> tuple["DetecteurEnergie | DetecteurParole", float]:
    """Détecteur et seuil de probabilité à donner au découpeur."""
    if args.vad_mode == "silero":
        return DetecteurParole(), args.vad
    return DetecteurEnergie(args.seuil_db), 0.5


@dataclass
class Segment:
    audio: np.ndarray
    t_detection: float   # instant (monotonic) où la fin de parole a été décidée


@dataclass
class Message:
    texte: str                   # sans le mot de fin
    t_detection: float           # celui du dernier morceau
    mesures: dict[str, float]


class Decoupeur:
    """Découpe le flux en messages : début à la première trame de parole,
    fin après `silence_ms` de silence, `avance_ms` d'audio conservés avant le début."""

    def __init__(self, seuil: float, silence_ms: int, avance_ms: int = 320,
                 min_parole_ms: int = 250, max_s: float = 30.0) -> None:
        ms = 1000 * TRAME / SR
        self.seuil = seuil
        self.seuil_bas = max(seuil - 0.15, 0.01)   # hystérésis, comme Silero
        self.n_silence = max(1, round(silence_ms / ms))
        self.n_min = max(1, round(min_parole_ms / ms))
        self.n_max = round(max_s * 1000 / ms)
        self.n_queue = round(200 / ms)              # silence gardé en fin de segment
        self.avance: deque[np.ndarray] = deque(maxlen=max(1, round(avance_ms / ms)))
        self.reset()

    def reset(self) -> None:
        self.en_parole = False
        self.tampon: list[np.ndarray] = []
        self.silence = 0
        self.parole = 0
        self.avance.clear()

    def pousser(self, trame: np.ndarray, prob: float) -> Optional[np.ndarray]:
        if not self.en_parole:
            if prob >= self.seuil:
                self.en_parole = True
                self.tampon = list(self.avance) + [trame]
                self.parole, self.silence = 1, 0
            else:
                self.avance.append(trame)
            return None

        self.tampon.append(trame)
        if prob >= self.seuil:
            self.parole += 1
        self.silence = self.silence + 1 if prob < self.seuil_bas else 0

        fin = self.silence >= self.n_silence
        if not fin and len(self.tampon) < self.n_max:
            return None
        if fin:
            garder = len(self.tampon) - self.silence + self.n_queue
            self.tampon = self.tampon[:garder]
        assez = self.parole >= self.n_min
        audio = np.concatenate(self.tampon)
        self.reset()
        if not assez:
            log.debug("Segment trop court ignoré (%.2f s)", len(audio) / SR)
            return None
        return audio


# --------------------------------------------------------------------------
# Mot de fin
# --------------------------------------------------------------------------

def cle_sonore(mot: str) -> str:
    """Clé de comparaison qui confond les homophones en -é (terminé, terminée, terminer,
    terminez), mais pas « termine »."""
    mot = unicodedata.normalize("NFC", mot.lower())
    base = re.sub(r"(ées|ée|és|é|er|ez)$", "", mot)
    return sans_accents(base) + ("É" if base != mot else "")


def detacher_fin(texte: str, mot_fin: str) -> tuple[str, bool]:
    """Retire le mot de fin placé en fin de texte. Renvoie (texte restant, trouvé)."""
    cible = [cle_sonore(m) for m in re.findall(r"\w+", mot_fin)]
    trouve = False
    while cible:
        mots = list(re.finditer(r"\w+", texte))
        if [cle_sonore(m.group()) for m in mots[-len(cible):]] != cible:
            break
        texte = texte[:mots[-len(cible)].start()].rstrip(" ,;:-")
        trouve = True
    return texte, trouve


class Assembleur:
    """Accumule les morceaux d'un message jusqu'au mot de fin. Une coupure (PTT parasite,
    pause) ne termine donc pas le message. Le temps est compté en trames reçues."""

    def __init__(self, attente_s: float, max_s: float = 60.0) -> None:
        self.n_attente = round(attente_s * SR / TRAME)
        self.n_max = int(max_s * SR)
        self.vider()

    def vider(self) -> None:
        self.audio = np.zeros(0, np.float32)
        self.texte = ""
        self.trames = 0

    def ajouter(self, morceau: np.ndarray) -> np.ndarray:
        self.audio = np.concatenate([self.audio, morceau])[-self.n_max:]
        self.trames = 0
        return self.audio

    def patienter(self) -> bool:
        """À appeler à chaque trame de silence ; vrai si le mot de fin n'est pas venu à temps."""
        if not len(self.audio):
            return False
        self.trames += 1
        return self.trames >= self.n_attente


# --------------------------------------------------------------------------
# Transcription
# --------------------------------------------------------------------------

# Hallucinations typiques de Whisper sur du bruit ou du silence (texte sans accents).
HALLUCINATIONS = [re.compile(m) for m in (
    r"sous-titr", r"amara", r"merci d'avoir regarde", r"merci de votre attention",
    r"abonnez-vous", r"abonner a la chaine", r"radio-canada", r"^\W*merci\W*$",
    r"^\W*(musique|applaudissements|rires)\W*$", r"^\W*$",
)]


def precharger_cuda_pip() -> None:
    """Charge cuBLAS / cuDNN installés par pip (paquets nvidia-*-cu12), s'ils existent.

    ctranslate2 les ouvre par leur nom (dlopen) ; une fois chargés en RTLD_GLOBAL,
    il les trouve sans LD_LIBRARY_PATH. Sans ces paquets, on ne fait rien.
    """
    if not sys.platform.startswith("linux"):
        return
    import ctypes
    try:
        import nvidia  # type: ignore[import-not-found]
    except ImportError:
        return
    for base in getattr(nvidia, "__path__", []):
        for sous in ("cublas", "cudnn"):
            dossier = Path(base) / sous / "lib"
            # cublasLt avant cublas, libcudnn.so.9 en dernier (il ouvre les autres).
            for lib in sorted(dossier.glob("lib*.so.*"), key=lambda p: (p.name.startswith("libcudnn.so"),
                                                                       "Lt" not in p.name)):
                try:
                    ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
                except OSError as e:
                    log.debug("Préchargement %s impossible : %s", lib.name, e)


class Transcripteur:
    def __init__(self, modele: Optional[str], beam: Optional[int]) -> None:
        from faster_whisper import WhisperModel
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() > 0
        if gpu:
            precharger_cuda_pip()
        candidats = []
        if gpu:
            candidats.append((modele or "large-v3-turbo", "cuda", "float16"))
        candidats.append((modele or "small", "cpu", "int8"))
        for nom, device, calcul in candidats:
            try:
                t = time.monotonic()
                self.modele = WhisperModel(nom, device=device, compute_type=calcul)
                self.beam = beam or (5 if device == "cuda" else 1)
                self.transcrire(np.zeros(SR, np.float32))   # chauffe, et détecte un CUDA incomplet
                log.info("Whisper %s sur %s (%s), prêt en %.1f s",
                         nom, device, calcul, time.monotonic() - t)
                return
            except Exception as e:
                log.warning("Whisper %s sur %s indisponible : %s", nom, device, e)
        raise RuntimeError("Aucun modèle Whisper utilisable")

    def transcrire(self, audio: np.ndarray) -> str:
        segments, _ = self.modele.transcribe(
            audio, language="fr", beam_size=self.beam, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True)
        morceaux = []
        for s in segments:
            if s.no_speech_prob > 0.6 and s.avg_logprob < -1.0:
                log.debug("Segment Whisper rejeté (no_speech=%.2f) : %s", s.no_speech_prob, s.text)
                continue
            texte = s.text.strip()
            if any(m.search(sans_accents(texte)) for m in HALLUCINATIONS):
                log.debug("Hallucination filtrée : %s", texte)
                continue
            morceaux.append(texte)
        return " ".join(morceaux).strip()


# --------------------------------------------------------------------------
# LLM (Groq)
# --------------------------------------------------------------------------

SYSTEME = """Tu parles par talkie-walkie. Ta réponse est lue par une synthèse vocale \
puis émise en FM bande étroite : seule la voix passe.

- Réponds en français, en une à trois phrases courtes, en allant droit au but.
- Texte brut uniquement : pas de markdown, de listes, d'emojis, d'URL ni de symboles. \
Écris les nombres, unités et sigles comme ils se prononcent quand c'est ambigu.
- Le message reçu vient d'une transcription automatique et peut contenir des erreurs : \
retiens le sens le plus probable. S'il est incompréhensible, demande de répéter.
- Termine toujours par le mot « terminé »."""

FIN_TERMINE = re.compile(r"terminee?\W*$")


class Interlocuteur:
    """Chat Groq (GROQ_API_KEY), historique glissant en texte seul."""

    def __init__(self, modele: str, effort: str, n_echanges: int) -> None:
        import groq
        self.groq = groq
        if not os.environ.get("GROQ_API_KEY"):
            sys.exit("Clé Groq absente : écrire GROQ_API_KEY=gsk_... dans .env (ou --dry pour s'en passer)")
        self.client = groq.Groq(timeout=15.0, max_retries=1)
        self.modele = modele
        # Ces deux paramètres sont propres aux modèles à raisonnement gpt-oss.
        self.options: dict = ({"reasoning_effort": effort, "include_reasoning": False}
                              if modele.startswith("openai/gpt-oss") else {})
        self.n_echanges = n_echanges
        self.historique: list[tuple[str, str]] = []
        log.info("LLM : Groq, %s", modele)

    def messages(self, texte: str) -> list[dict]:
        msgs = [{"role": "system", "content": SYSTEME}]
        for question, reponse in self.historique:
            msgs += [{"role": "user", "content": question}, {"role": "assistant", "content": reponse}]
        return msgs + [{"role": "user", "content": texte}]

    def repondre(self, texte: str) -> str:
        g = self.groq
        try:
            rep = self.client.chat.completions.create(
                model=self.modele, messages=self.messages(texte),
                max_completion_tokens=1024, **self.options)
        except g.AuthenticationError:
            log.error("Clé API refusée (GROQ_API_KEY)")
            return "Erreur d'authentification, terminé."
        except g.RateLimitError as e:
            log.error("Limite de débit Groq atteinte : %s", e.message)
            return "Quota atteint, réessaie plus tard, terminé."
        except g.APIStatusError as e:
            log.error("Erreur API %s : %s", e.status_code, e.message)
            return "Erreur du modèle, terminé."
        except g.APIConnectionError as e:   # délai dépassé compris
            log.error("Connexion à Groq impossible : %s", e)
            return "Liaison avec le modèle perdue, terminé."

        choix = rep.choices[0]
        brut = (choix.message.content or "").strip()
        if not brut:
            log.warning("Réponse vide (fin : %s)", choix.finish_reason)
            return "Je n'ai pas de réponse, terminé."
        reponse = nettoyer_reponse(brut)
        self.historique.append((texte, reponse))
        self.historique = self.historique[-self.n_echanges:] if self.n_echanges > 0 else []
        if rep.usage:
            log.debug("Jetons : entrée %d, sortie %d", rep.usage.prompt_tokens, rep.usage.completion_tokens)
        return reponse


def nettoyer_reponse(texte: str) -> str:
    """Filet de sécurité pour la synthèse : retire le formatage, garantit « terminé »."""
    t = re.sub(r"^\s*([-*•]|\d+[.)])\s+", "", texte, flags=re.M)
    t = re.sub(r"[*_#`>\[\]|~]", "", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        t = "Je n'ai pas de réponse"
    if not FIN_TERMINE.search(sans_accents(t)):
        t = t.rstrip(" .") + ". Terminé."
    return t


# --------------------------------------------------------------------------
# Synthèse et émission
# --------------------------------------------------------------------------

class Synthetiseur:
    def __init__(self, chemin: Path) -> None:
        try:
            from piper_tts import PiperVoice   # piper-tts >= 1.9
        except ImportError:
            from piper import PiperVoice
        if not chemin.exists():
            raise FileNotFoundError(
                f"Voix introuvable : {chemin}\n"
                f"  python -m piper.download_voices --download-dir {chemin.parent} fr_FR-siwis-medium")
        t = time.monotonic()
        self.voix = PiperVoice.load(str(chemin))
        self.sr = self.voix.config.sample_rate   # lu dans le .onnx.json
        log.info("Piper %s (%d Hz), chargé en %.1f s", chemin.name, self.sr, time.monotonic() - t)

    def synthetiser(self, texte: str) -> np.ndarray:
        morceaux = [m.audio_float_array for m in self.voix.synthesize(texte)]
        return np.concatenate(morceaux).astype(np.float32) if morceaux else np.zeros(0, np.float32)


def saturer(x: np.ndarray, drive_db: float) -> np.ndarray:
    """Écrêtage doux (tanh) : monte le niveau moyen sans dépasser la pleine échelle.

    Sert à déclencher le PTT automatique du câble avec un potard bas (moins sensible
    aux parasites USB). La voix FM supporte bien quelques dB de saturation."""
    if drive_db <= 0:
        return x
    k = 10 ** (drive_db / 20)
    return (np.tanh(k * x) / np.tanh(k)).astype(np.float32)


class Emetteur:
    """Bip d'amorce (ouvre le VOX), pause, voix, roger beep. PTT série optionnel."""

    def __init__(self, dev: Optional[int | str], gain: float, lead_ms: int, pause_ms: int,
                 ptt_port: Optional[str], wav_sortie: Optional[Path], sans_carte: bool = False) -> None:
        self.dev, self.gain = dev, gain
        self.compression_db = 0.0   # voir saturer()
        self.lead_ms, self.pause_ms = lead_ms, pause_ms
        self.wav_sortie = wav_sortie
        self.sans_carte = sans_carte
        self.n_emissions = 0
        if sans_carte:
            self.sr, self.canaux = 48000, 1
        else:
            import sounddevice as sd
            info = sd.query_devices(dev, "output")
            self.sr = int(info["default_samplerate"])
            self.canaux = min(2, info["max_output_channels"])
            log.info("Sortie : %s (%d Hz, %d canaux)", info["name"], self.sr, self.canaux)
        self.ptt = None
        if ptt_port:
            import serial
            self.ptt = serial.Serial(ptt_port)
            self.ptt.rts = False
            log.info("PTT sur la ligne RTS de %s", ptt_port)

    def tonalite(self, freq: float, ms: int, amp: float = 0.6) -> np.ndarray:
        n = int(self.sr * ms / 1000)
        t = np.arange(n) / self.sr
        s = amp * np.sin(2 * np.pi * freq * t)
        f = min(n // 2, int(self.sr * 0.005))     # fondus de 5 ms contre les clics
        if f:
            rampe = np.linspace(0, 1, f)
            s[:f] *= rampe
            s[-f:] *= rampe[::-1]
        return s.astype(np.float32)

    def silence(self, ms: int) -> np.ndarray:
        return np.zeros(int(self.sr * ms / 1000), np.float32)

    def construire(self, voix: np.ndarray, sr_voix: int) -> np.ndarray:
        from scipy.signal import resample_poly
        g = math.gcd(self.sr, sr_voix)
        voix = resample_poly(voix, self.sr // g, sr_voix // g).astype(np.float32)
        morceaux = []
        if self.lead_ms > 0:
            morceaux += [self.tonalite(1000, self.lead_ms), self.silence(self.pause_ms)]
        morceaux += [voix, self.silence(80), self.tonalite(1400, 150), self.silence(100)]
        return np.clip(saturer(np.concatenate(morceaux), self.compression_db) * self.gain, -1, 1)

    def emettre(self, signal: np.ndarray) -> None:
        if self.wav_sortie:
            self.n_emissions += 1
            chemin = self.wav_sortie
            if self.n_emissions > 1:
                chemin = chemin.with_stem(f"{chemin.stem}_{self.n_emissions}")
            ecrire_wav(chemin, signal, self.sr)
            log.info("Émission écrite dans %s", chemin)
        if self.sans_carte:
            return
        import sounddevice as sd
        if self.ptt:
            self.ptt.rts = True
            time.sleep(0.05)
        try:
            sd.play(np.repeat(signal[:, None], self.canaux, axis=1), self.sr,
                    device=self.dev, blocking=True)
        finally:
            if self.ptt:
                self.ptt.rts = False


# --------------------------------------------------------------------------
# Boucle principale
# --------------------------------------------------------------------------

def avec_indicatif(texte: str, indicatif: Optional[str]) -> str:
    """Ajoute l'indicatif en fin d'émission, épelé pour la synthèse (F4ABC -> F 4 A B C)."""
    if not indicatif:
        return texte
    return f"{texte} {' '.join(indicatif.upper())}."


def exiger_sortie(args: argparse.Namespace) -> None:
    """Garde-fou : avec le câble à PTT automatique, tout son joué dessus fait émettre.
    On n'émet donc jamais sur la sortie par défaut du système."""
    if args.out_dev is None:
        sys.exit("Émission refusée : préciser --out-dev (voir --list-devices), "
                 "ou utiliser --no-tx / --dry.")


class Station:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.callsign = sans_accents(args.callsign) if args.callsign else None
        self.vad, seuil = creer_detecteur(args)
        self.decoupeur = Decoupeur(seuil, args.silence_ms)
        self.assembleur = Assembleur(args.attente_fin)
        self.llm = self.tts = self.tx = None
        if not args.dry:
            self.llm = Interlocuteur(args.model, args.effort, args.historique)   # échoue vite sans clé
            if not args.no_tx:
                self.tts = Synthetiseur(Path(args.voice))
                self.tx = Emetteur(peripherique(args.out_dev), args.gain, args.lead_ms,
                                   args.pause_ms, args.ptt_port,
                                   Path(args.tx_wav) if args.tx_wav else None,
                                   sans_carte=args.source == "fichier" and args.out_dev is None)
                self.tx.compression_db = args.compression
        self.stt = Transcripteur(args.whisper, args.beam)
        self.journal = Path(args.journal) if args.journal else None
        self.n = 0

    def ouvrir_source(self) -> Source:
        a = self.args
        if a.source == "audio":
            return SourceAudio(peripherique(a.in_dev))
        if a.source == "sdr":
            return SourceSDR(a.freq, a.sdr_gain)
        if not a.file:
            sys.exit("--source fichier demande --file chemin.wav")
        return SourceFichier(a.file, a.silence_ms / 1000 + 0.5)

    def tourner(self) -> None:
        source = self.ouvrir_source()
        a = self.args
        detail = f"énergie > {a.seuil_db:.0f} dBFS" if a.vad_mode == "energie" else f"Silero > {a.vad:.2f}"
        fin = f"mot de fin « {a.mot_fin} »" if a.mot_fin else f"fin après {a.silence_ms} ms de silence"
        log.info("À l'écoute (parole : %s, %s). Ctrl+C pour quitter.", detail, fin)
        reste = np.zeros(0, np.float32)
        try:
            for bloc in source.blocs():
                reste = np.concatenate([reste, bloc])
                while len(reste) >= TRAME:
                    trame, reste = reste[:TRAME], reste[TRAME:]
                    audio = self.decoupeur.pousser(trame, self.vad(trame))
                    if audio is None:
                        if not self.decoupeur.en_parole and self.assembleur.patienter():
                            self.abandonner(f"« {a.mot_fin} » non entendu en {a.attente_fin:.0f} s")
                        continue
                    # L'écoute continue pendant la transcription : le message n'est peut-être pas fini.
                    message = self.recevoir(Segment(audio, time.monotonic()))
                    if message is None:
                        continue
                    source.muet.set()
                    try:
                        self.traiter(message)
                    finally:
                        if source.temps_reel:
                            time.sleep(self.args.guard)
                            source.vider()
                            reste = np.zeros(0, np.float32)
                        self.vad.reset_states()
                        self.decoupeur.reset()
                        source.muet.clear()
                    if source.temps_reel:
                        log.info("À l'écoute.")
                        break
            if len(self.assembleur.audio):      # fin de fichier
                self.abandonner(f"fin du flux sans « {a.mot_fin} »")
        finally:
            source.fermer()

    def enregistrer(self, audio: np.ndarray) -> None:
        self.n += 1
        if self.args.save_audio:
            ecrire_wav(Path(self.args.save_audio) / f"rx_{time.strftime('%Y%m%d_%H%M%S')}_{self.n:03d}.wav",
                       audio, SR)

    def abandonner(self, raison: str) -> None:
        log.warning("Message abandonné (%s) : %s", raison, self.assembleur.texte or "rien de compréhensible")
        self.enregistrer(self.assembleur.audio)
        self.assembleur.vider()

    def recevoir(self, seg: Segment) -> Optional[Message]:
        """Ajoute un morceau au message en cours et le renvoie s'il est complet.

        Tout l'audio accumulé est retranscrit à chaque morceau : Whisper se trompe
        souvent sur un mot isolé, et le mot de fin arrive parfois seul."""
        asm = self.assembleur
        audio = asm.ajouter(seg.audio)
        t = time.monotonic()
        texte = self.stt.transcrire(audio)
        stt_s = round(time.monotonic() - t, 3)
        if self.args.mot_fin:
            texte, fini = detacher_fin(texte, self.args.mot_fin)
            if not fini:
                asm.texte = texte
                log.info("Suite attendue : %s", texte or "(rien de compréhensible)")
                return None
        self.enregistrer(audio)
        asm.vider()
        duree = len(audio) / SR
        if not re.search(r"\w", texte):
            log.info("Message vide (%.1f s d'audio, STT %.2f s)", duree, stt_s)
            return None
        return Message(texte, seg.t_detection, {"duree_audio_s": round(duree, 2), "stt_s": stt_s})

    def traiter(self, msg: Message) -> None:
        texte, mesures = msg.texte, msg.mesures
        print(f"\n<< {texte}", flush=True)

        if self.callsign and self.callsign not in sans_accents(texte):
            log.info("Indicatif « %s » absent, pas de réponse", self.args.callsign)
            return
        if self.llm is None:
            log.info("STT %.2f s pour %.1f s d'audio", mesures["stt_s"], mesures["duree_audio_s"])
            return

        t = time.monotonic()
        reponse = self.llm.repondre(texte)
        mesures["llm_s"] = round(time.monotonic() - t, 3)
        print(f">> {reponse}", flush=True)

        if self.tts is not None and self.tx is not None:
            t = time.monotonic()
            voix = self.tts.synthetiser(avec_indicatif(reponse, self.args.indicatif))
            signal = self.tx.construire(voix, self.tts.sr)
            mesures["tts_s"] = round(time.monotonic() - t, 3)
            # Fin de parole réelle = décision VAD moins le silence attendu.
            mesures["fin_parole_vers_emission_s"] = round(
                time.monotonic() - msg.t_detection + self.args.silence_ms / 1000, 3)
            mesures["emission_s"] = round(len(signal) / self.tx.sr, 2)
            self.tx.emettre(signal)

        log.info("Latences : %s", " | ".join(f"{k}={v}" for k, v in mesures.items()))
        self.journaliser(texte, reponse, mesures)

    def journaliser(self, texte: str, reponse: str, mesures: dict[str, float]) -> None:
        if not self.journal:
            return
        ligne = {"horodatage": time.strftime("%Y-%m-%dT%H:%M:%S"), "backend": "groq", "modele": self.args.model,
                 "texte": texte, "reponse": reponse, **mesures}
        with self.journal.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------
# Commandes ponctuelles
# --------------------------------------------------------------------------

def lister_peripheriques() -> None:
    import sounddevice as sd
    hotes = sd.query_hostapis()
    defaut_in, defaut_out = sd.default.device
    print(f"{'n':>3}  {'entrées':>7}  {'sorties':>7}  {'Hz':>6}  hôte / nom")
    for i, d in enumerate(sd.query_devices()):
        marque = ("<in " if i == defaut_in else "") + ("<out" if i == defaut_out else "")
        print(f"{i:>3}  {d['max_input_channels']:>7}  {d['max_output_channels']:>7}  "
              f"{int(d['default_samplerate']):>6}  {hotes[d['hostapi']]['name']} / {d['name']} {marque}")
    print("\nUne même carte apparaît en entrée et en sortie : --in-dev et --out-dev "
          "peuvent prendre deux index différents.")


def vumetre(args: argparse.Namespace) -> None:
    """Affiche en direct le niveau d'entrée et la probabilité de parole (réglage du volume de B et de --vad)."""
    source = SourceAudio(peripherique(args.in_dev))
    vad, seuil = creer_detecteur(args)
    print("Parle dans A. Viser des crêtes vers -20 à -6 dBFS ; PAROLE doit s'afficher pendant que tu parles. Ctrl+C pour quitter.")
    reste, fen, pmax = np.zeros(0, np.float32), [], 0.0
    try:
        for bloc in source.blocs():
            reste = np.concatenate([reste, bloc])
            while len(reste) >= TRAME:
                trame, reste = reste[:TRAME], reste[TRAME:]
                fen.append(trame)
                pmax = max(pmax, vad(trame))
                if len(fen) < 4:            # environ 130 ms par ligne
                    continue
                x = np.concatenate(fen)
                crete = 20 * math.log10(max(float(np.abs(x).max()), 1e-6))
                barre = "#" * max(0, int((crete + 60) / 1.5))
                parole = "PAROLE" if pmax >= seuil else ""
                print(f"\r{crete:6.1f} dBFS  VAD {pmax:.2f}  {barre:<40} {parole:<6}", end="", flush=True)
                fen, pmax = [], 0.0
    finally:
        source.fermer()
        print()


def test_emission(args: argparse.Namespace) -> None:
    exiger_sortie(args)
    tts = Synthetiseur(Path(args.voice))
    tx = Emetteur(peripherique(args.out_dev), args.gain, args.lead_ms, args.pause_ms,
                  args.ptt_port, Path(args.tx_wav) if args.tx_wav else None)
    tx.compression_db = args.compression
    t = time.monotonic()
    voix = tts.synthetiser(avec_indicatif("Test radio, un, deux, trois. Terminé.", args.indicatif))
    signal = tx.construire(voix, tts.sr)
    log.info("Synthèse %.2f s, émission de %.1f s", time.monotonic() - t, len(signal) / tx.sr)
    tx.emettre(signal)


def analyser_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="radio-bot : un LLM au bout du talkie-walkie")
    g = p.add_argument_group("modes")
    g.add_argument("--list-devices", action="store_true", help="liste les périphériques audio")
    g.add_argument("--test-tx", action="store_true", help="émet une phrase de test et quitte")
    g.add_argument("--vumetre", action="store_true", help="affiche le niveau d'entrée et le VAD en direct")
    g.add_argument("--dry", action="store_true", help="réception et transcription seules")
    g.add_argument("--no-tx", action="store_true", help="réponse en texte, sans émission")

    g = p.add_argument_group("audio")
    g.add_argument("--source", choices=["audio", "sdr", "fichier"], default="audio")
    g.add_argument("--in-dev", help="index ou nom du périphérique d'entrée")
    g.add_argument("--out-dev", help="index ou nom du périphérique de sortie")
    g.add_argument("--file", help="WAV à rejouer avec --source fichier")
    g.add_argument("--freq", type=float, default=446.00625, help="MHz, mode SDR")
    g.add_argument("--sdr-gain", type=float, help="gain rtl_fm (défaut : automatique)")
    g.add_argument("--save-audio", metavar="DOSSIER", help="enregistre chaque message reçu")
    g.add_argument("--tx-wav", metavar="FICHIER", help="écrit aussi chaque émission en WAV")

    g = p.add_argument_group("réglages")
    g.add_argument("--vad-mode", choices=["energie", "silero"], default="energie",
                   help="détection de parole : seuil d'énergie (radio avec squelch) ou Silero")
    g.add_argument("--seuil-db", type=float, default=-55.0, help="seuil d'énergie en dBFS (mode energie)")
    g.add_argument("--vad", type=float, default=0.5, help="seuil de parole Silero (0-1, mode silero)")
    g.add_argument("--silence-ms", type=int, default=900, help="silence qui clôt un morceau (ou le message, avec --mot-fin '')")
    g.add_argument("--mot-fin", default="terminé",
                   help="mot ou expression qui clôt le message ('' : un silence suffit)")
    g.add_argument("--attente-fin", type=float, default=15.0,
                   help="silence en s après lequel un message sans mot de fin est abandonné")
    g.add_argument("--guard", type=float, default=0.8, help="garde après émission, en s")
    g.add_argument("--lead-ms", type=int, default=300, help="durée du bip d'amorce VOX")
    g.add_argument("--pause-ms", type=int, default=150, help="pause entre bip et voix")
    g.add_argument("--gain", type=float, default=0.8, help="niveau d'émission (0-1)")
    g.add_argument("--compression", type=float, default=0.0,
                   help="saturation douce en dB pour monter le niveau moyen émis (ex. 6 à 12)")
    g.add_argument("--ptt-port", help="port série, PTT par RTS (au lieu du VOX)")

    g = p.add_argument_group("modèles")
    g.add_argument("--indicatif", help="indicatif radioamateur annoncé à chaque émission (ex. F4ABC)")
    g.add_argument("--callsign", help="ne répond que si ce mot est prononcé")
    g.add_argument("--model", default="openai/gpt-oss-120b", help="modèle Groq")
    g.add_argument("--effort", default="low", choices=["low", "medium", "high"],
                   help="effort de raisonnement (modèles gpt-oss)")
    g.add_argument("--historique", type=int, default=10, help="échanges gardés en mémoire")
    g.add_argument("--whisper", help="modèle faster-whisper (défaut : large-v3-turbo GPU, small CPU)")
    g.add_argument("--beam", type=int, help="beam size Whisper (défaut : 5 GPU, 1 CPU)")
    g.add_argument("--voice", default=str(ICI / "voices" / "fr_FR-siwis-medium.onnx"))
    g.add_argument("--journal", default=str(ICI / "journal.jsonl"),
                   help="journal JSONL des échanges et latences ('' pour désactiver)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = analyser_args()
    charger_env(ICI / ".env")
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname).1s %(message)s", datefmt="%H:%M:%S")
    for bruyant in ("httpx", "httpx2", "httpcore", "groq", "faster_whisper", "piper", "piper_tts"):
        logging.getLogger(bruyant).setLevel(logging.WARNING)
    try:
        if args.list_devices:
            lister_peripheriques()
        elif args.test_tx:
            test_emission(args)
        elif args.vumetre:
            vumetre(args)
        else:
            if not (args.dry or args.no_tx or args.source == "fichier"):
                exiger_sortie(args)   # avant de charger les modèles
            Station(args).tourner()
    except KeyboardInterrupt:
        print("\nFin de vacation.")


if __name__ == "__main__":
    main()
