"""Download and run the pretrained LSTM music-generation model."""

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
    """Download and load the pretrained LSTM model and REMI tokenizer."""

    import torch
    from huggingface_hub import hf_hub_download
    from miditok import REMI
    from safetensors.torch import load_model

    # Download model configuration.
    config_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=f"{MODEL_SUBDIRECTORY}/{MODEL_CONFIG_FILENAME}",
        )
    )

    # Download pretrained LSTM weights.
    weights_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=f"{MODEL_SUBDIRECTORY}/{MODEL_WEIGHTS_FILENAME}",
        )
    )

    # Download tokenizer configuration.
    tokenizer_path = Path(
        hf_hub_download(
            repo_id=MODEL_REPO_ID,
            filename=TOKENIZER_FILENAME,
        )
    )

    raw_config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    model_name = raw_config.get("model")

    if model_name != "lstm":
        raise ValueError(
            f"Expected the published 'lstm' checkpoint, "
            f"received {model_name!r}."
        )

    model_config_data = raw_config.get("model_config")

    if not isinstance(model_config_data, dict):
        raise ValueError(
            "The pretrained model config has no valid 'model_config'."
        )

    from src.model import LSTMConfig, build_lstm

    config = LSTMConfig(**model_config_data)

    model = build_lstm(config)

    # Load pretrained weights.
    load_model(
        model,
        str(weights_path),
        strict=True,
    )

    model.to(torch.device("cpu"))
    model.eval()

    # Load REMI tokenizer.
    tokenizer = REMI(params=str(tokenizer_path))

    if len(tokenizer) != config.vocab_size:
        raise ValueError(
            "Tokenizer/model vocabulary mismatch: "
            f"tokenizer has {len(tokenizer)} tokens "
            f"but model expects {config.vocab_size}."
        )

    return model, tokenizer, raw_config


def _special_token_id(
    tokenizer: Any,
    candidates: tuple[str, ...],
) -> int | None:
    """Find a special token ID from possible token names."""

    for token_name in candidates:
        try:
            token_id = tokenizer[token_name]

            if isinstance(token_id, int):
                return token_id

        except (
            KeyError,
            TypeError,
            AttributeError,
        ):
            continue

    return None


def _get_special_ids(
    tokenizer: Any,
) -> tuple[int, int, set[int]]:
    """Retrieve BOS, EOS, PAD and MASK token IDs."""

    bos_id = _special_token_id(
        tokenizer,
        ("BOS_None", "SOS_None"),
    )

    eos_id = _special_token_id(
        tokenizer,
        ("EOS_None",),
    )

    pad_id = _special_token_id(
        tokenizer,
        ("PAD_None",),
    )

    mask_id = _special_token_id(
        tokenizer,
        ("MASK_None",),
    )

    if bos_id is None or eos_id is None:
        raise ValueError(
            "The downloaded tokenizer does not contain "
            "the expected BOS/EOS tokens."
        )

    banned = {
        token_id
        for token_id in (
            bos_id,
            pad_id,
            mask_id,
            3,
        )
        if token_id is not None
    }

    return bos_id, eos_id, banned


def _encode_primer(
    tokenizer: Any,
    midi_path: Path,
) -> list[int]:
    """Encode a solo-piano MIDI primer using the REMI tokenizer."""

    import pretty_midi
    from symusic import Score

    source = pretty_midi.PrettyMIDI(str(midi_path))

    piano_tracks = [
        instrument
        for instrument in source.instruments
        if not instrument.is_drum
    ]

    if not piano_tracks:
        raise ValueError(
            "The uploaded MIDI does not contain "
            "a non-drum instrument."
        )

    # Merge non-drum tracks into a single piano track.
    notes = []

    for instrument in piano_tracks:
        for note in instrument.notes:
            notes.append(
                pretty_midi.Note(
                    velocity=int(note.velocity),
                    pitch=int(note.pitch),
                    start=float(note.start),
                    end=float(note.end),
                )
            )

    if not notes:
        raise ValueError(
            "The uploaded MIDI contains no notes."
        )

    # Estimate MIDI tempo.
    try:
        tempo = float(source.estimate_tempo())

        if not 20 <= tempo <= 300:
            tempo = 120.0

    except Exception:
        tempo = 120.0

    # Create normalized piano MIDI.
    merged = pretty_midi.PrettyMIDI(
        initial_tempo=tempo
    )

    piano = pretty_midi.Instrument(
        program=0,
        is_drum=False,
        name="Piano",
    )

    piano.notes = sorted(
        notes,
        key=lambda note: (
            note.start,
            note.pitch,
            note.end,
        ),
    )

    merged.instruments.append(piano)

    # Temporarily save and tokenize the normalized MIDI.
    with tempfile.NamedTemporaryFile(
        suffix=".mid",
        delete=False,
    ) as temporary:

        normalized_path = Path(temporary.name)

    try:
        merged.write(str(normalized_path))

        score = Score.from_file(
            str(normalized_path)
        )

        encoded = tokenizer(score)

    finally:
        normalized_path.unlink(
            missing_ok=True
        )

    sequences = (
        encoded
        if isinstance(encoded, (list, tuple))
        else [encoded]
    )

    if not sequences:
        raise ValueError(
            "The MIDI primer could not be tokenized."
        )

    # Extract token IDs.
    token_ids = [
        int(token)
        for sequence in sequences
        for token in sequence.ids
    ]

    if not token_ids:
        raise ValueError(
            "The MIDI primer produced an empty token sequence."
        )

    # Limit primer length.
    return token_ids[-1024:]


def _sample_next_token(
    logits,
    temperature: float,
    top_k: int,
    top_p: float,
    banned_ids: set[int],
) -> int:
    """Sample the next token using temperature, top-k and top-p."""

    import torch

    scores = logits.float().clone()

    # Prevent special tokens from being generated.
    if banned_ids:
        valid_banned = [
            token
            for token in banned_ids
            if 0 <= token < scores.numel()
        ]

        if valid_banned:
            scores[valid_banned] = float("-inf")

    # Greedy sampling.
    if temperature <= 0:
        return int(
            scores.argmax().item()
        )

    scores = scores / temperature

    # Top-k sampling.
    if top_k > 0 and top_k < scores.numel():

        threshold = torch.topk(
            scores,
            top_k,
        ).values[-1]

        scores[scores < threshold] = float("-inf")

    # Top-p sampling.
    if 0 < top_p < 1:

        sorted_scores, sorted_indices = torch.sort(
            scores,
            descending=True,
        )

        probabilities = torch.softmax(
            sorted_scores,
            dim=-1,
        )

        cumulative = probabilities.cumsum(
            dim=-1
        )

        remove = (
            cumulative - probabilities
        ) >= top_p

        sorted_scores[remove] = float("-inf")

        filtered = torch.full_like(
            scores,
            float("-inf"),
        )

        scores = filtered.scatter(
            0,
            sorted_indices,
            sorted_scores,
        )

    # Convert logits into probabilities.
    probabilities = torch.softmax(
        scores,
        dim=-1,
    )

    if (
        not torch.isfinite(probabilities).all()
        or probabilities.sum() <= 0
    ):
        raise RuntimeError(
            "The model produced an invalid sampling distribution."
        )

    # Randomly select the next token.
    return int(
        torch.multinomial(
            probabilities,
            num_samples=1,
        ).item()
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
    """Generate a MIDI continuation using the pretrained LSTM."""

    import torch
    from miditok import TokSequence

    # Validate generation parameters.
    if max_new_tokens < 16:
        raise ValueError(
            "Generate at least 16 tokens."
        )

    if temperature <= 0:
        raise ValueError(
            "Temperature must be greater than zero."
        )

    if not 0 < top_p <= 1:
        raise ValueError(
            "Top-p must be in the interval (0, 1]."
        )

    torch.manual_seed(seed)

    bos_id, eos_id, banned_ids = _get_special_ids(
        tokenizer
    )

    # Prepare the initial prompt.
    if primer_midi is not None:

        if not primer_midi.exists():
            raise FileNotFoundError(
                f"Primer MIDI not found: {primer_midi}"
            )

        prompt = _encode_primer(
            tokenizer,
            primer_midi,
        )

    else:
        prompt = [bos_id]

    device = torch.device("cpu")

    model.eval()

    produced: list[int] = []

    # Autoregressive token generation.
    with torch.inference_mode():

        prompt_tensor = torch.tensor(
            [prompt],
            dtype=torch.long,
            device=device,
        )

        logits, state = model(
            prompt_tensor
        )

        next_logits = logits[0, -1]

        for _ in range(max_new_tokens):

            next_id = _sample_next_token(
                next_logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                banned_ids=banned_ids,
            )

            # Stop when EOS is generated.
            if next_id == eos_id:
                break

            produced.append(next_id)

            next_tensor = torch.tensor(
                [[next_id]],
                dtype=torch.long,
                device=device,
            )

            logits, state = model(
                next_tensor,
                state,
            )

            next_logits = logits[0, -1]

    # Keep the primer when continuing an uploaded MIDI.
    output_ids = [
        token_id
        for token_id in (*prompt, *produced)
        if (
            token_id not in banned_ids
            and token_id != eos_id
        )
    ]

    if not output_ids:
        raise RuntimeError(
            "The model stopped before producing "
            "any musical tokens. Try a MIDI primer "
            "or a different random seed."
        )

    # Create output directory.
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = output_dir / (
        f"generated_{timestamp}_"
        f"{uuid.uuid4().hex[:6]}.mid"
    )

    # --------------------------------------------------
    # MIDI DECODING FIX
    # --------------------------------------------------

    # Ensure that the model generated a flat list of IDs.
    if not all(
        isinstance(token_id, int)
        for token_id in output_ids
    ):
        raise TypeError(
            "Expected a flat list of integer token IDs "
            "for MIDI decoding."
        )

    # Create a MidiTok token sequence.
    # are_ids_encoded=True indicates that the IDs are
    # already BPE-encoded by the tokenizer.
    token_sequence = TokSequence(
        ids=[
            int(token_id)
            for token_id in output_ids
        ],
        are_ids_encoded=True,
    )

    # Decode token sequence into a MIDI file.
    decoded = tokenizer.decode(
        token_sequence,
        output_path=str(output_path),
    )

    # Fallback: save the returned MIDI object if needed.
    if not output_path.exists() and decoded is not None:

        if hasattr(decoded, "dump_midi"):

            decoded.dump_midi(
                str(output_path)
            )

        elif hasattr(decoded, "dump"):

            decoded.dump(
                str(output_path)
            )

    # --------------------------------------------------
    # VALIDATE GENERATED MIDI
    # --------------------------------------------------

    if (
        not output_path.exists()
        or output_path.stat().st_size < 100
    ):
        raise RuntimeError(
            "The tokenizer did not create a valid MIDI file. "
            "Check that the checkpoint and tokenizer versions match."
        )

    return output_path