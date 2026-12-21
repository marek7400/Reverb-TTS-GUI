import json
import re
import shutil
import threading
from pathlib import Path
import gradio as gr
import numpy as np
import soundfile as sf
from reverb_tts import TTS

MODEL_ID = "software-mansion/Reverb-TTS"
BASE_DIR = Path(__file__).resolve().parent
VOICES_DIR = (BASE_DIR / "voices").resolve()
VOICES_DIR.mkdir(parents=True, exist_ok=True)
VOICES_JSON = VOICES_DIR / "voices.json"
OUTPUT_DIR = (BASE_DIR / "outputs").resolve()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["pl", "en", "de", "fr", "es", "it", "pt", "nl", "ru", "ja", "zh", "ko"]
FALLBACK_VOICES = ["en_male_narrator_1"]

print("Ładowanie modelu Reverb-TTS... (przy pierwszym uruchomieniu pobierze się z Hugging Face)")
tts = TTS.from_pretrained(MODEL_ID)
SAMPLE_RATE = int(getattr(tts, "sample_rate", 24000) or 24000)
print(f"Model załadowany! sample_rate={SAMPLE_RATE}")

# Współdzielony licznik generacji (tts.generate jest blokujące, więc przerywa kolejkę i pomija zapis)
_GEN_LOCK = threading.Lock()
_GEN_COUNTER = 0
_CANCELLED_GEN_ID = 0
_ACTIVE_GEN_ID = 0


def _start_generation() -> int:
    global _GEN_COUNTER, _ACTIVE_GEN_ID
    with _GEN_LOCK:
        _GEN_COUNTER += 1
        _ACTIVE_GEN_ID = _GEN_COUNTER
        return _GEN_COUNTER


def _request_stop(status_label: str) -> str:
    global _CANCELLED_GEN_ID
    with _GEN_LOCK:
        _CANCELLED_GEN_ID = max(_CANCELLED_GEN_ID, _ACTIVE_GEN_ID, _GEN_COUNTER)
        gen_id = _CANCELLED_GEN_ID
    return (
        f"{status_label}: STOP wysłany (#{gen_id}). Uwaga: tts.generate() nie ma przerwania w środku "
        f"kroku GPU/CPU — wynik zostanie pominięty po zakończeniu bieżącego wywołania."
    )


def _is_cancelled(gen_id: int) -> bool:
    with _GEN_LOCK:
        return _CANCELLED_GEN_ID >= gen_id


def get_available_voices(tts_instance) -> list[str]:
    preset_attr = getattr(tts_instance, "preset_voices", None)
    if callable(preset_attr):
        try:
            voices = [str(v) for v in preset_attr() if v]
            if voices:
                return voices
        except Exception:
            pass
    elif isinstance(preset_attr, dict) and preset_attr:
        return sorted(str(k) for k in preset_attr.keys())
    elif isinstance(preset_attr, (list, tuple, set)) and preset_attr:
        return sorted(str(v) for v in preset_attr)

    return FALLBACK_VOICES.copy()


def load_local_voices() -> dict[str, dict[str, str]]:
    if not VOICES_JSON.exists():
        return {}
    try:
        data = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"Błąd odczytu {VOICES_JSON}: {exc}")
        return {}

    if not isinstance(data, dict):
        return {}

    loaded: dict[str, dict[str, str]] = {}
    for name, cfg in data.items():
        if not isinstance(cfg, dict):
            continue
        file_rel = cfg.get("file", "")
        transcript = cfg.get("transcript", "")
        lang = str(cfg.get("language", "")).strip()
        audio_path = (VOICES_DIR / file_rel).resolve()
        if not file_rel or not audio_path.exists():
            print(f"Pominięto głos '{name}': brak pliku {audio_path}")
            continue
        loaded[f"local:{name}"] = {
            "audio_path": str(audio_path),
            "transcript": str(transcript).strip(),
            "language": lang,
        }
    return loaded


def order_voices(model_presets: list[str], local_voice_keys: list[str]) -> list[str]:
    locals_sorted = sorted(local_voice_keys, key=lambda s: s.lower())
    pl_presets = sorted([v for v in model_presets if v.lower().startswith("pl")], key=lambda s: s.lower())
    other_presets = sorted(
        [v for v in model_presets if not v.lower().startswith("pl") and v not in locals_sorted],
        key=lambda s: s.lower(),
    )
    ordered: list[str] = []
    for item in locals_sorted + pl_presets + other_presets:
        if item not in ordered:
            ordered.append(item)
    return ordered


def _sanitize_voice_filename(name: str) -> str:
    cleaned = re.sub(r"[^0-9A-Za-ząćęłńóśźżĄĆĘŁŃÓŚŹŻ_-]+", "_", name.strip()).strip("_")
    return cleaned or "voice"


def save_cloned_voice_to_library(
    voice_name: str,
    ref_audio_path: str,
    ref_transcript: str,
    language: str,
    overwrite: bool = False,
):
    clean_name = (voice_name or "").strip()
    if not clean_name:
        raise gr.Error("Podaj nazwę głosu, pod którą ma być widoczny na liście.")
    if not ref_audio_path or not Path(ref_audio_path).exists():
        raise gr.Error("Najpierw wgraj lub nagraj próbkę głosu.")
    if not ref_transcript or not ref_transcript.strip():
        raise gr.Error("Wpisz dokładną transkrypcję próbki audio.")

    data: dict = {}
    if VOICES_JSON.exists():
        try:
            loaded = json.loads(VOICES_JSON.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception as exc:
            raise gr.Error(f"Nie udało się odczytać {VOICES_JSON}: {exc}") from exc

    if clean_name in data and not overwrite:
        raise gr.Error(
            f"Głos '{clean_name}' już istnieje w voices.json. Zaznacz 'Nadpisz istniejący' lub wpisz inną nazwę."
        )

    src_path = Path(ref_audio_path)
    ext = src_path.suffix.lower() if src_path.suffix.lower() in {".wav", ".mp3", ".flac", ".ogg", ".m4a"} else ".wav"
    safe_stem = _sanitize_voice_filename(clean_name)
    dest_path = (VOICES_DIR / f"{safe_stem}{ext}").resolve()

    try:
        if ext == ".wav":
            shutil.copyfile(src_path, dest_path)
        else:
            audio_data, sr = sf.read(str(src_path))
            dest_path = (VOICES_DIR / f"{safe_stem}.wav").resolve()
            sf.write(dest_path, audio_data, sr)
    except Exception as exc:
        raise gr.Error(f"Nie udało się zapisać pliku audio do voices/: {exc}") from exc

    data[clean_name] = {
        "file": dest_path.name,
        "transcript": ref_transcript.strip(),
        "language": language,
    }

    try:
        VOICES_JSON.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        raise gr.Error(f"Nie udało się zapisać {VOICES_JSON}: {exc}") from exc

    global LOCAL_VOICES, ALL_VOICES
    LOCAL_VOICES = load_local_voices()
    ALL_VOICES = order_voices(MODEL_PRESETS, list(LOCAL_VOICES.keys()))
    new_key = f"local:{clean_name}"
    selected_val = new_key if new_key in ALL_VOICES else (ALL_VOICES[0] if ALL_VOICES else None)

    return (
        gr.Dropdown(choices=ALL_VOICES, value=selected_val),
        f"Zapisano jako '{new_key}' ({dest_path.name}) w voices\\voices.json.",
    )


def build_voice_from_reference(tts_instance, audio_path: str, transcript: str, language: str):
    return tts_instance.voice(
        audio=audio_path,
        text=transcript,
        language=language,
    )


MODEL_PRESETS = get_available_voices(tts)
LOCAL_VOICES = load_local_voices()
ALL_VOICES = order_voices(MODEL_PRESETS, list(LOCAL_VOICES.keys()))

print("Dostępne głosy preset:", MODEL_PRESETS)
print("Wczytane głosy lokalne:", list(LOCAL_VOICES.keys()))
print("Kolejność głosów w GUI:", ALL_VOICES)


def _meta_path_for(wav_path: Path) -> Path:
    return wav_path.with_suffix(".json")


def _load_meta_for_wav(wav_path: Path) -> dict:
    meta_path = _meta_path_for(wav_path)
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_wav_with_meta(
    audio_np: np.ndarray,
    prefix: str,
    text: str,
    language: str,
    voice_name: str,
    speed: float,
    seed: int,
) -> Path:
    existing = sorted(OUTPUT_DIR.glob(f"{prefix}_*.wav"))
    next_idx = len(existing) + 1
    out_path = OUTPUT_DIR / f"{prefix}_{next_idx:03d}.wav"
    while out_path.exists():
        next_idx += 1
        out_path = OUTPUT_DIR / f"{prefix}_{next_idx:03d}.wav"

    sf.write(out_path, audio_np, SAMPLE_RATE)
    duration_sec = float(len(audio_np) / SAMPLE_RATE) if SAMPLE_RATE else 0.0

    meta = {
        "text": text,
        "language": language,
        "voice": voice_name,
        "speed": float(speed),
        "seed": int(seed),
        "duration_sec": duration_sec,
    }
    _meta_path_for(out_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def list_output_files() -> list[str]:
    files = sorted(
        OUTPUT_DIR.glob("*.wav"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return [p.name for p in files]


def _resolve_output_file(filename: str | None) -> Path | None:
    if not filename:
        return None
    candidate = (OUTPUT_DIR / Path(filename).name).resolve()
    if candidate.parent != OUTPUT_DIR or not candidate.exists() or candidate.suffix.lower() != ".wav":
        return None
    return candidate


def _format_file_info(filename: str | None) -> str:
    path = _resolve_output_file(filename)
    if not path:
        return "Brak plików WAV w folderze outputs."
    size_kb = path.stat().st_size / 1024
    meta = _load_meta_for_wav(path)
    extra = ""
    if meta:
        extra = (
            f" • Głos: {meta.get('voice', '?')} • Język: {meta.get('language', '?')} "
            f"• Tempo: {meta.get('speed', '?')}"
        )
    return f"Plik: {path.name} • Rozmiar: {size_kb:.1f} KB{extra}"


def _format_output_text(filename: str | None) -> str:
    path = _resolve_output_file(filename)
    if not path:
        return "Brak wybranego pliku WAV."
    meta = _load_meta_for_wav(path)
    text = str(meta.get("text", "")).strip()
    if not text:
        return "Dla tego pliku nie zapisano tekstu (starszy plik WAV)."
    return text


def _delete_buttons_update(has_files: bool):
    return gr.Button(interactive=has_files), gr.Button(interactive=has_files)


def refresh_outputs_ui(preferred: str | None = None):
    files = list_output_files()
    has_files = bool(files)
    selected = preferred if preferred in files else (files[0] if files else None)
    audio_val = str((OUTPUT_DIR / selected).resolve()) if selected else None
    info_val = _format_file_info(selected)
    text_val = _format_output_text(selected)
    del_btn, del_all_btn = _delete_buttons_update(has_files)
    return gr.Dropdown(choices=files, value=selected), audio_val, info_val, text_val, del_btn, del_all_btn


def preview_output_file(filename: str | None):
    path = _resolve_output_file(filename)
    if not path:
        return None, "Brak wybranego pliku WAV.", _format_output_text(None)
    return str(path), _format_file_info(path.name), _format_output_text(path.name)


def delete_output_file(filename: str | None):
    path = _resolve_output_file(filename)
    if not path:
        raise gr.Error("Wybierz poprawny plik WAV do usunięcia.")
    meta_path = _meta_path_for(path)
    try:
        path.unlink()
        if meta_path.exists():
            meta_path.unlink()
    except Exception as exc:
        raise gr.Error(f"Nie udało się usunąć pliku '{path.name}': {exc}") from exc

    files = list_output_files()
    has_files = bool(files)
    next_file = files[0] if files else None
    next_audio = str((OUTPUT_DIR / next_file).resolve()) if next_file else None
    info = _format_file_info(next_file)
    status = f"Usunięto: {path.name}" if not next_file else f"Usunięto: {path.name} | {info}"
    del_btn, del_all_btn = _delete_buttons_update(has_files)
    return (
        gr.Dropdown(choices=files, value=next_file),
        next_audio,
        status,
        _format_output_text(next_file),
        del_btn,
        del_all_btn,
    )


def delete_all_output_files():
    files = list(OUTPUT_DIR.glob("*.wav"))
    if not files:
        del_btn, del_all_btn = _delete_buttons_update(False)
        return (
            gr.Dropdown(choices=[], value=None),
            None,
            "Brak plików WAV w folderze outputs.",
            _format_output_text(None),
            del_btn,
            del_all_btn,
        )

    removed = 0
    errors: list[str] = []
    for path in files:
        resolved = _resolve_output_file(path.name)
        if not resolved:
            continue
        meta_path = _meta_path_for(resolved)
        try:
            resolved.unlink()
            if meta_path.exists():
                meta_path.unlink()
            removed += 1
        except Exception as exc:
            errors.append(f"{path.name}: {exc}")

    remaining_files = list_output_files()
    has_remaining = bool(remaining_files)
    next_file = remaining_files[0] if remaining_files else None
    next_audio = str((OUTPUT_DIR / next_file).resolve()) if next_file else None

    if errors:
        status = f"Usunięto {removed} plików, błędy: {'; '.join(errors)}"
    else:
        status = f"Usunięto wszystkie pliki ({removed})."

    del_btn, del_all_btn = _delete_buttons_update(has_remaining)
    return (
        gr.Dropdown(choices=remaining_files, value=next_file),
        next_audio,
        status,
        _format_output_text(next_file),
        del_btn,
        del_all_btn,
    )


def generate_preset(text: str, language: str, voice_name: str, speed: float = 1.0, seed: int = -1):
    gen_id = _start_generation()
    if not text or not text.strip():
        raise gr.Error("Wpisz tekst do wygenerowania.")

    clean_text = text.strip()
    selected_voice = (voice_name or "").strip() or ALL_VOICES[0]
    gen_kwargs = {"speed": float(speed)}
    if seed is not None and int(seed) >= 0:
        gen_kwargs["seed"] = int(seed)

    try:
        if selected_voice in LOCAL_VOICES:
            info = LOCAL_VOICES[selected_voice]
            if not info["transcript"]:
                raise gr.Error(f"Brak transkrypcji dla '{selected_voice}' w voices.json.")
            voice_lang = info["language"] or language
            voice = build_voice_from_reference(
                tts,
                audio_path=info["audio_path"],
                transcript=info["transcript"],
                language=voice_lang,
            )
            prefix = "local"
        else:
            voice = tts.preset_voice(selected_voice)
            prefix = "preset"
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(
            f"Nie udało się załadować głosu '{selected_voice}'. Szczegóły: {exc}"
        ) from exc

    if _is_cancelled(gen_id):
        dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui()
        return gr.skip(), "Przerwano przed generacją.", dd, "Status: zatrzymano (STOP).", txt_val, del_btn, del_all_btn, gr.skip()

    try:
        audio = tts.generate(clean_text, voice, language=language, **gen_kwargs)
    except Exception as exc:
        raise gr.Error(f"Błąd podczas generowania mowy: {exc}") from exc

    if _is_cancelled(gen_id):
        dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui()
        return gr.skip(), "Przerwano (wynik pominięto po STOP).", dd, "Status: zatrzymano (STOP).", txt_val, del_btn, del_all_btn, gr.skip()

    audio_np = np.asarray(audio, dtype=np.float32)
    saved_path = _save_wav_with_meta(
        audio_np=audio_np,
        prefix=prefix,
        text=clean_text,
        language=language,
        voice_name=selected_voice,
        speed=float(speed),
        seed=int(seed) if seed is not None else -1,
    )
    dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui(preferred=saved_path.name)
    return (
        (SAMPLE_RATE, audio_np),
        str(saved_path),
        dd,
        f"Status: gotowe ({saved_path.name}).",
        txt_val,
        del_btn,
        del_all_btn,
        gr.Tabs(selected="outputs_tab"),
    )


def generate_clone(
    text: str,
    language: str,
    ref_audio_path: str,
    ref_transcript: str,
    speed: float = 1.0,
    seed: int = -1,
):
    gen_id = _start_generation()
    if not text or not text.strip():
        raise gr.Error("Wpisz tekst do wygenerowania.")
    if not ref_audio_path:
        raise gr.Error("Wgraj lub nagraj próbkę głosu (3–10 sekund).")
    if not ref_transcript or not ref_transcript.strip():
        raise gr.Error("Wpisz dokładną transkrypcję próbki audio.")

    clean_text = text.strip()
    gen_kwargs = {"speed": float(speed)}
    if seed is not None and int(seed) >= 0:
        gen_kwargs["seed"] = int(seed)

    try:
        voice = build_voice_from_reference(
            tts,
            audio_path=ref_audio_path,
            transcript=ref_transcript.strip(),
            language=language,
        )
        if _is_cancelled(gen_id):
            dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui()
            return gr.skip(), "Przerwano przed generacją.", dd, "Status: zatrzymano (STOP).", txt_val, del_btn, del_all_btn, gr.skip()
        audio = tts.generate(clean_text, voice, language=language, **gen_kwargs)
    except Exception as exc:
        raise gr.Error(f"Błąd podczas klonowania/generowania: {exc}") from exc

    if _is_cancelled(gen_id):
        dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui()
        return gr.skip(), "Przerwano (wynik pominięto po STOP).", dd, "Status: zatrzymano (STOP).", txt_val, del_btn, del_all_btn, gr.skip()

    audio_np = np.asarray(audio, dtype=np.float32)
    saved_path = _save_wav_with_meta(
        audio_np=audio_np,
        prefix="clone",
        text=clean_text,
        language=language,
        voice_name="clone_reference",
        speed=float(speed),
        seed=int(seed) if seed is not None else -1,
    )
    dd, _, _, txt_val, del_btn, del_all_btn = refresh_outputs_ui(preferred=saved_path.name)
    return (
        (SAMPLE_RATE, audio_np),
        str(saved_path),
        dd,
        f"Status: gotowe ({saved_path.name}).",
        txt_val,
        del_btn,
        del_all_btn,
        gr.Tabs(selected="outputs_tab"),
    )


CUSTOM_CSS = """
.text-header-row {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 8px !important;
    margin-bottom: 4px !important;
}
.text-header-label {
    font-size: 0.92rem;
    font-weight: 600;
    color: #e2e8f0;
    margin: 0;
}
.clear-btn-inline button,
button.clear-btn-inline {
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 12px !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    line-height: 1 !important;
    border-radius: 6px !important;
}
"""

initial_files = list_output_files()
initial_has_files = bool(initial_files)
initial_selected = initial_files[0] if initial_files else None
initial_audio = str((OUTPUT_DIR / initial_selected).resolve()) if initial_selected else None
initial_voice = ALL_VOICES[0] if ALL_VOICES else "en_male_narrator_1"

with gr.Blocks(title="Reverb-TTS Local GUI") as demo:
    gr.Markdown("# Reverb-TTS – lokalne GUI")
    gr.Markdown(
        f"Folder: `K:\\reverbTTS` • Głosy: `{', '.join(ALL_VOICES)}` • "
        f"Zapis WAV: `{OUTPUT_DIR}`"
    )

    with gr.Tabs(selected="preset_tab") as main_tabs:
        with gr.Tab("Gotowy głos (Preset + lokalne)", id="preset_tab"):
            with gr.Row():
                with gr.Column(scale=2):
                    with gr.Row(elem_classes=["text-header-row"]):
                        gr.Markdown("Tekst do przeczytania", elem_classes=["text-header-label"])
                        p_clear_btn = gr.Button("WYCZYŚĆ", size="sm", elem_classes=["clear-btn-inline"])
                    p_text = gr.Textbox(
                        show_label=False,
                        lines=5,
                        placeholder="Wpisz tekst po polsku lub w innym języku...",
                        value="",
                    )
                    with gr.Row():
                        p_lang = gr.Dropdown(choices=LANGUAGES, value="pl", label="Język")
                        p_voice = gr.Dropdown(
                            choices=ALL_VOICES,
                            value=initial_voice,
                            allow_custom_value=True,
                            label="Głos (najpierw local, potem pl, potem reszta)",
                        )
                    with gr.Row():
                        p_speed = gr.Slider(0.1, 3.0, value=1.0, step=0.05, label="Tempo (speed)")
                        p_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = losowy)")
                    with gr.Row():
                        p_stop_btn = gr.Button("STOP", variant="stop")
                        p_btn = gr.Button("Generuj mowę", variant="primary")
                    p_status = gr.Textbox(label="Status", value="Status: gotowy.", interactive=False)
                with gr.Column(scale=1):
                    p_out = gr.Audio(label=f"Wynik ({SAMPLE_RATE} Hz)", type="numpy")
                    p_file = gr.Textbox(label="Zapisany plik WAV", interactive=False)

            p_clear_btn.click(fn=lambda: "", outputs=p_text)

        with gr.Tab("Klonowanie głosu", id="clone_tab"):
            with gr.Row():
                with gr.Column(scale=2):
                    c_audio = gr.Audio(
                        label="Próbka głosu (3–10 s, czyste nagranie bez szumów)",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    c_transcript = gr.Textbox(
                        label="Dokładna transkrypcja próbki",
                        lines=2,
                        placeholder="Wpisz słowo w słowo to, co jest mówione w nagraniu powyżej...",
                    )
                    with gr.Row():
                        c_save_name = gr.Textbox(
                            label="Nazwa głosu na liście (do zapisu w voices/)",
                            placeholder="np. gosztyla_nowy",
                            scale=3,
                        )
                        c_overwrite = gr.Checkbox(
                            label="Nadpisz istniejący",
                            value=False,
                            scale=1,
                        )
                        c_save_voice_btn = gr.Button("Zapisz głos do voices/", scale=2)
                    c_save_status = gr.Textbox(
                        label="Status zapisu głosu",
                        value="",
                        interactive=False,
                    )
                    with gr.Row(elem_classes=["text-header-row"]):
                        gr.Markdown("Tekst do przeczytania", elem_classes=["text-header-label"])
                        c_clear_btn = gr.Button("WYCZYŚĆ", size="sm", elem_classes=["clear-btn-inline"])
                    c_text = gr.Textbox(
                        show_label=False,
                        lines=4,
                        placeholder="Wpisz tekst, który ma zostać wygenerowany...",
                        value="",
                    )
                    with gr.Row():
                        c_lang = gr.Dropdown(choices=LANGUAGES, value="pl", label="Język")
                        c_speed = gr.Slider(0.1, 3.0, value=1.0, step=0.05, label="Tempo (speed)")
                        c_seed = gr.Number(value=-1, precision=0, label="Seed (-1 = losowy)")
                    with gr.Row():
                        c_stop_btn = gr.Button("STOP", variant="stop")
                        c_btn = gr.Button("Sklonuj i generuj", variant="primary")
                    c_status = gr.Textbox(label="Status", value="Status: gotowy.", interactive=False)
                with gr.Column(scale=1):
                    c_out = gr.Audio(label=f"Wynik ({SAMPLE_RATE} Hz)", type="numpy")
                    c_file = gr.Textbox(label="Zapisany plik WAV", interactive=False)

            c_clear_btn.click(fn=lambda: "", outputs=c_text)
            c_save_voice_btn.click(
                fn=save_cloned_voice_to_library,
                inputs=[c_save_name, c_audio, c_transcript, c_lang, c_overwrite],
                outputs=[p_voice, c_save_status],
            )

        with gr.Tab("Pliki outputs", id="outputs_tab"):
            gr.Markdown("Wybierz plik z listy, aby go odsłuchać, zobaczyć użyty tekst lub usunąć plik.")
            with gr.Row():
                with gr.Column(scale=1):
                    o_dropdown = gr.Dropdown(
                        choices=initial_files,
                        value=initial_selected,
                        label="Lista plików WAV (od najnowszych)",
                        interactive=True,
                    )
                    with gr.Row():
                        o_refresh_btn = gr.Button("Odśwież listę")
                        o_delete_btn = gr.Button(
                            "Usuń wybrany plik",
                            variant="stop",
                            interactive=initial_has_files,
                        )
                        o_delete_all_btn = gr.Button(
                            "Usuń wszystkie",
                            variant="stop",
                            interactive=initial_has_files,
                        )
                    o_info = gr.Textbox(
                        label="Informacje o pliku",
                        value=_format_file_info(initial_selected),
                        interactive=False,
                    )
                with gr.Column(scale=2):
                    o_player = gr.Audio(
                        label="Odsłuch wybranego pliku",
                        value=initial_audio,
                        type="filepath",
                        interactive=False,
                        elem_id="outputs_player",
                    )
                    o_text = gr.Textbox(
                        label="Tekst użyty do generowania",
                        value=_format_output_text(initial_selected),
                        lines=5,
                        interactive=False,
                    )

            o_dropdown.change(
                fn=preview_output_file,
                inputs=o_dropdown,
                outputs=[o_player, o_info, o_text],
            )
            o_refresh_btn.click(
                fn=refresh_outputs_ui,
                outputs=[o_dropdown, o_player, o_info, o_text, o_delete_btn, o_delete_all_btn],
            )
            o_delete_btn.click(
                fn=delete_output_file,
                inputs=o_dropdown,
                outputs=[o_dropdown, o_player, o_info, o_text, o_delete_btn, o_delete_all_btn],
            )
            o_delete_all_btn.click(
                fn=delete_all_output_files,
                outputs=[o_dropdown, o_player, o_info, o_text, o_delete_btn, o_delete_all_btn],
            )

    p_event = p_btn.click(
        fn=generate_preset,
        inputs=[p_text, p_lang, p_voice, p_speed, p_seed],
        outputs=[p_out, p_file, o_dropdown, p_status, o_text, o_delete_btn, o_delete_all_btn, main_tabs],
    )
    p_stop_btn.click(
        fn=lambda: _request_stop("Preset"),
        outputs=p_status,
        cancels=[p_event],
    )

    c_event = c_btn.click(
        fn=generate_clone,
        inputs=[c_text, c_lang, c_audio, c_transcript, c_speed, c_seed],
        outputs=[c_out, c_file, o_dropdown, c_status, o_text, o_delete_btn, o_delete_all_btn, main_tabs],
    )
    c_stop_btn.click(
        fn=lambda: _request_stop("Klonowanie"),
        outputs=c_status,
        cancels=[c_event],
    )

    demo.load(
        fn=refresh_outputs_ui,
        outputs=[o_dropdown, o_player, o_info, o_text, o_delete_btn, o_delete_all_btn],
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
    )