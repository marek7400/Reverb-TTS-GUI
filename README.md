# Reverb-TTS - lokalne GUI (Gradio)

Lokalny interfejs webowy (Gradio) dla modelu **Reverb-TTS** ([https://huggingface.co/software-mansion/Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS), [repozytorium modelu](https://github.com/software-mansion-labs/Reverb-TTS)) z obsługą głosów preset, lokalnej biblioteki głosów w `voices/voices.json`, klonowania głosu oraz podglądu wygenerowanych plików WAV wraz z tekstem źródłowym.



https://github.com/user-attachments/assets/082941ff-ff3d-4f4f-9366-c7506418e056



## Wymagania

* Python 3.10+ (zalecane osobne środowisko wirtualne `venv`)
* Karta GPU z CUDA (zalecane do generowania TTS) lub CPU
* Dostęp do internetu przy pierwszym uruchomieniu (pobranie wag modelu z Hugging Face)

## Instalacja w osobnym środowisku (`venv`)

### Windows (PowerShell / CMD)

```powershell
git clone https://github.com/marek7400/Reverb-TTS-GUI.git reverbTTS
cd reverbTTS

python -m venv venv
.\venv\Scripts\activate

python -m pip install --upgrade pip
pip install gradio numpy soundfile reverb-tts
```

*(Opcjonalnie, jeśli `reverb-tts` nie instaluje odpowiedniego PyTorch dla Twojego GPU, zainstaluj `torch` zgodnie z konfiguracją CUDA przed uruchomieniem aplikacji.)*

### Linux / macOS

```sh
git clone https://github.com/marek7400/Reverb-TTS-GUI.git reverbTTS
cd reverbTTS

python3 -m venv venv
source venv/bin/activate

python -m pip install --upgrade pip
pip install gradio numpy soundfile reverb-tts
```

## Uruchomienie

Po aktywacji środowiska venv:

```sh
python app.py
```

Interfejs uruchomi się lokalnie pod adresem http://127.0.0.1:7860 (i powinien otworzyć się w przeglądarce).

## Struktura folderów

* `app.py` - główny skrypt GUI
* `voices/` - próbki audio głosów lokalnych oraz `voices.json`
* `outputs/` - zapisywane pliki `*.wav` oraz towarzyszące metadane `*.json` (tekst, język, głos, tempo, seed, czas trwania)

### Przykład `voices/voices.json`

```json
{
  "nazwa_glosu": {
    "file": "probka.wav",
    "transcript": "Dokładna transkrypcja próbki audio.",
    "language": "pl"
  }
}
```

## Funkcje

* **Gotowy głos (Preset + lokalne)** - generowanie mowy z wyborem języka, tempa (speed) i seed.
* **Klonowanie głosu** - wgranie lub nagranie próbki (3-10 s), transkrypcja oraz opcjonalny zapis głosu do `voices/voices.json`.
* **Pliki outputs** - odsłuch WaveSurfer, podgląd tekstu użytego do generowania, odświeżanie listy oraz usuwanie pojedynczego lub wszystkich plików.
* **STOP** - wysłanie sygnału przerwania dla bieżącej kolejki (ponieważ `tts.generate()` jest wywołaniem blokującym, aktywny krok kończy się, ale wynik po STOP nie jest zapisywany).

## Uwagi

* Użycie głosu sklonowanego z innego języka (np. próbka angielska przy `language="pl"`) jest obsługiwane, ale może wpływać na akcent i artykulację.
* Model źródłowy: [https://huggingface.co/software-mansion/Reverb-TTS](https://huggingface.co/software-mansion/Reverb-TTS).
* Oficjalne repozytorium modelu: [https://github.com/software-mansion-labs/Reverb-TTS](https://github.com/software-mansion-labs/Reverb-TTS).
