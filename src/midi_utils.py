"""Helpers for inspecting generated MIDI files."""

from pathlib import Path

import pretty_midi


def midi_summary(path: Path) -> str:
    midi = pretty_midi.PrettyMIDI(str(path))
    notes = [note for instrument in midi.instruments for note in instrument.notes]
    duration = midi.get_end_time()
    pitch_range = (
        f"{min(note.pitch for note in notes)}–{max(note.pitch for note in notes)}"
        if notes
        else "n/a"
    )
    return (
        f"Duration: {duration:.1f} seconds  |  "
        f"Notes: {len(notes)}  |  "
        f"Instruments: {len(midi.instruments)}  |  "
        f"Pitch range: {pitch_range}"
    )
