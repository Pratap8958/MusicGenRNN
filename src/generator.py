# --------------------------------------------------
    # MIDI DECODING
    # --------------------------------------------------

    from miditok import TokSequence

    # Ensure the model generated a flat list of integer IDs.
    if not all(
        isinstance(token_id, int)
        for token_id in output_ids
    ):
        raise TypeError(
            "Expected a flat list of integer token IDs."
        )

    # Create the token sequence.
    token_sequence = TokSequence(
        ids=[int(token_id) for token_id in output_ids],
        are_ids_encoded=True,
    )

    # Populate the token representation from the IDs.
    tokenizer.complete_sequence(token_sequence)

    # REMI expects a list of TokSequence objects,
    # representing individual token streams/tracks.
    decoded = tokenizer.decode(
        [token_sequence],
        output_path=str(output_path),
    )

    # Fallback: save the returned Score if necessary.
    if not output_path.exists() and decoded is not None:
        if hasattr(decoded, "dump_midi"):
            decoded.dump_midi(str(output_path))
        elif hasattr(decoded, "dump"):
            decoded.dump(str(output_path))

    # Validate the generated MIDI file.
    if (
        not output_path.exists()
        or output_path.stat().st_size < 100
    ):
        raise RuntimeError(
            "MIDI decoding failed. The tokenizer did not "
            "produce a valid MIDI file."
        )