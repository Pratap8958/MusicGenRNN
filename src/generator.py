"""Download and run the pretrained LSTM symbolic music model."""

from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import (
    MODEL_CONFIG_FILENAME,
    MODEL_REPO_ID,
    MODEL_SUBDIRECTORY,
    MODEL_WEIGHTS_FILENAME,
    TOKENIZER_FILENAME,
)


def load_pretrained_assets():
    """Download and load the LSTM checkpoint and its matching REMI tokenizer."""
    import torch
    from huggingface_hub import hf_hub_download
    from miditok import REMI
    from safetensors.torch import load_model

    config_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=f"{MODEL_SUBDIRECTORY}/{MODEL_CONFIG_FILENAME}",
        )
    )
    weights_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=f"{MODEL_SUBDIRECTORY}/{MODEL_WEIGHTS_FILENAME}",
        )
    )
    tokenizer_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=TOKENIZER_FILENAME,
        )
    )

    raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    if raw_config.get("model") != "lstm":
        raise ValueError(
            "The downloaded checkpoint config does not identify the LSTM model."
        )

    model_config_data = raw_config.get("model_config")
    if not isinstance(model_config_data, dict):
        raise ValueError("The checkpoint config has no valid 'model_config' object.")

    from src.model import LSTMConfig, build_lstm

    config = LSTMConfig(**model_config_data)
    model = build_lstm(config)
    load_model(model, str(weights_path), strict=True)
    model.to(torch.device("cpu"))
    model.eval()

    tokenizer = REMI(params=str(tokenizer_path))
    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            "Tokenizer/model vocabulary mismatch: "
            f"tokenizer has {len(tokenizer)} entries, but the model expects "
            f"{config.vocab_size}."
        )

    return model, tokenizer, raw_config


def _special_token_id(tokenizer: Any, names: tuple[str, ...]) -> int | None:
    """Return the ID of the first available named special token."""
    for name in names:
        try:
            token_id = tokenizer[name]
        except (KeyError, TypeError, AttributeError):
            continue
        if isinstance(token_id, int):
            return token_id
    return None


def _get_special_ids(tokenizer: Any) -> tuple[int, int, set[int]]:
    """Find BOS/EOS and tokens that must not be sampled as music events."""
    bos_id = _special_token_id(tokenizer, ("BOS_None", "SOS_None"))
    eos_id = _special_token_id(tokenizer, ("EOS_None",))
    pad_id = _special_token_id(tokenizer, ("PAD_None",))
    mask_id = _special_token_id(tokenizer, ("MASK_None",))

    if bos_id is None or eos_id is None:
        raise ValueError(
            "The tokenizer is missing the expected BOS_None or EOS_None token."
        )

    banned_ids = {
        token_id
        for token_id in (bos_id, pad_id, mask_id)
        if token_id is not None
    }
    return bos_id, eos_id, banned_ids


def _encode_primer(tokenizer: Any, midi_path: Path) -> list[int]:
    """Normalize an uploaded MIDI to one piano track and encode it with REMI+BPE."""
    import pretty_midi
    from symusic import Score

    source = pretty_midi.PrettyMIDI(str(midi_path))
    non_drum_tracks = [track for track in source.instruments if not track.is_drum]
    if not non_drum_tracks:
        raise ValueError("The uploaded MIDI contains no non-drum instrument track.")

    notes = []
    for track in non_drum_tracks:
        for note in track.notes:
            notes.append(
                pretty_midi.Note(
                    velocity=int(note.velocity),
                    pitch=int(note.pitch),
                    start=float(note.start),
                    end=float(note.end),
                )
            )
    if not notes:
        raise ValueError("The uploaded MIDI contains no notes.")

    try:
        tempo = float(source.estimate_tempo())
        if not 20 <= tempo <= 300:
            tempo = 120.0
    except Exception:
        tempo = 120.0

    normalized = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    piano = pretty_midi.Instrument(program=0, is_drum=False, name="Piano")
    piano.notes = sorted(notes, key=lambda note: (note.start, note.pitch, note.end))
    normalized.instruments.append(piano)

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as temporary:
        normalized_path = Path(temporary.name)

    try:
        normalized.write(str(normalized_path))
        score = Score.from_file(str(normalized_path))
        encoded = tokenizer(score)
    finally:
        normalized_path.unlink(missing_ok=True)

    sequences = encoded if isinstance(encoded, (list, tuple)) else [encoded]
    if not sequences:
        raise ValueError("MidiTok returned no token sequence for the primer.")

    token_ids: list[int] = []
    for sequence in sequences:
        if sequence.ids is None:
            raise ValueError("MidiTok returned a primer sequence without token IDs.")
        token_ids.extend(int(token_id) for token_id in sequence.ids)

    if not token_ids:
        raise ValueError("The uploaded MIDI produced an empty token sequence.")

    # Keep the tail so a long uploaded file does not exceed the LSTM context.
    return token_ids[-1024:]


def _sample_next_token(
    logits,
    temperature: float,
    top_k: int,
    top_p: float,
    banned_ids: set[int],
) -> int:
    """Sample one token with temperature, top-k and nucleus filtering."""
    import torch

    scores = logits.float().clone()
    valid_banned = [
        token_id for token_id in banned_ids if 0 <= token_id < scores.numel()
    ]
    if valid_banned:
        scores[valid_banned] = float("-inf")

    if temperature <= 0:
        return int(torch.argmax(scores).item())

    scores = scores / temperature

    if 0 < top_k < scores.numel():
        threshold = torch.topk(scores, top_k).values[-1]
        scores[scores < threshold] = float("-inf")

    if 0 < top_p < 1:
        sorted_scores, sorted_indices = torch.sort(scores, descending=True)
        sorted_probabilities = torch.softmax(sorted_scores, dim=-1)
        cumulative_probabilities = torch.cumsum(sorted_probabilities, dim=-1)
        remove = (cumulative_probabilities - sorted_probabilities) >= top_p
        sorted_scores[remove] = float("-inf")
        filtered_scores = torch.full_like(scores, float("-inf"))
        scores = filtered_scores.scatter(0, sorted_indices, sorted_scores)

    probabilities = torch.softmax(scores, dim=-1)
    if not torch.isfinite(probabilities).all() or probabilities.sum().item() <= 0:
        raise RuntimeError("The model produced an invalid token probability distribution.")

    return int(torch.multinomial(probabilities, num_samples=1).item())


def _decode_output_ids(tokenizer: Any, output_ids: list[int], output_path: Path) -> None:
    """Decode BPE-encoded REMI IDs and save MIDI bytes safely.

    Do not pass ``output_path`` to ``tokenizer.decode`` here. MidiTok forwards
    that argument to Symusic's ``Score.dump_midi``; some hosted runtime/path
    combinations can fail there with ``RuntimeError: File not found`` even
    though the destination directory exists. Instead, decode in memory and
    write the MIDI bytes with pathlib.
    """
    from miditok import TokSequence

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not output_ids:
        raise ValueError("Cannot decode an empty token sequence.")

    sequence = TokSequence(
        ids=[int(token_id) for token_id in output_ids],
        are_ids_encoded=True,
    )

    # Expand BPE IDs into the tokenizer's base vocabulary, then populate tokens.
    tokenizer.decode_token_ids(sequence)
    tokenizer.complete_sequence(sequence)

    # Decode without asking MidiTok/Symusic to write to a filesystem path.
    decoded_score = tokenizer.decode([sequence])
    if decoded_score is None or not hasattr(decoded_score, "dumps_midi"):
        raise RuntimeError(
            "MidiTok did not return a Symusic Score with MIDI serialization support."
        )

    midi_data = decoded_score.dumps_midi()
    if not isinstance(midi_data, (bytes, bytearray)) or len(midi_data) < 14:
        raise RuntimeError("The decoder returned invalid or empty MIDI data.")

    # Write atomically so Streamlit never observes a partially written file.
    temporary_path = output_path.with_name(output_path.name + ".tmp")
    try:
        temporary_path.write_bytes(midi_data)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    if not output_path.is_file() or output_path.stat().st_size < 14:
        raise RuntimeError(
            f"MIDI file was not created successfully at: {output_path}"
        )

    # Validate the MIDI and ensure it contains at least one note event.
    import pretty_midi

    try:
        parsed_midi = pretty_midi.PrettyMIDI(str(output_path))
    except Exception as exc:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"The decoder wrote a file, but it is not a readable MIDI: {exc}"
        ) from exc

    note_count = sum(len(track.notes) for track in parsed_midi.instruments)
    if note_count == 0:
        output_path.unlink(missing_ok=True)
        raise RuntimeError(
            "The decoded MIDI contains no notes. Try a different random seed "
            "or upload a short solo-piano MIDI primer."
        )


def generate_midi(
    model,
    tokenizer,
    output_dir: Path,
    max_new_tokens: int = 512,
    temperature: float = 0.9,
    top_k: int = 32,
    top_p: float = 0.95,
    seed: int = 1337,
    primer_midi: Path | None = None,
) -> Path:
    """Generate a symbolic piano MIDI using the pretrained LSTM."""
    import torch

    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be at least 1.")
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")
    if not 0 < top_p <= 1:
        raise ValueError("top_p must be in the interval (0, 1].")

    torch.manual_seed(int(seed))
    bos_id, eos_id, banned_ids = _get_special_ids(tokenizer)

    if primer_midi is not None:
        primer_midi = Path(primer_midi)
        if not primer_midi.is_file():
            raise FileNotFoundError(f"MIDI primer not found: {primer_midi}")
        prompt_ids = _encode_primer(tokenizer, primer_midi)
    else:
        prompt_ids = [bos_id]

    device = torch.device("cpu")
    model.to(device)
    model.eval()
    generated_ids: list[int] = []

    with torch.inference_mode():
        prompt_tensor = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=device,
        )
        logits, recurrent_state = model(prompt_tensor)
        next_logits = logits[0, -1]

        for _ in range(int(max_new_tokens)):
            next_id = _sample_next_token(
                next_logits,
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                banned_ids=banned_ids,
            )
            if next_id == eos_id:
                break

            generated_ids.append(next_id)
            next_tensor = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, recurrent_state = model(next_tensor, recurrent_state)
            next_logits = logits[0, -1]

    # Retain the primer tokens for continuation, but do not export BOS/PAD/MASK/EOS.
    output_ids = [
        token_id
        for token_id in (*prompt_ids, *generated_ids)
        if token_id not in banned_ids and token_id != eos_id
    ]
    if not output_ids:
        raise RuntimeError(
            "The model ended before producing any musical tokens. "
            "Try another seed or provide a short MIDI primer."
        )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"generated_{timestamp}_{uuid.uuid4().hex[:6]}.mid"

    _decode_output_ids(tokenizer, output_ids, output_path)
    return output_path
