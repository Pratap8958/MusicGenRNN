from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.config import APP_NAME, MODEL_REPO_ID
from src.generator import generate_midi, load_pretrained_assets
from src.midi_utils import midi_summary

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner=False)
def get_model_assets():
    """Download and cache the pretrained LSTM, tokenizer and configuration."""
    return load_pretrained_assets()


st.set_page_config(page_title=APP_NAME, page_icon="🎼", layout="wide")
st.title("🎼 Music Generation using RNN")
st.caption(
    "Symbolic piano music generation using a pretrained, three-layer LSTM "
    "checkpoint. No model training is performed."
)

with st.sidebar:
    st.header("Generation settings")
    max_new_tokens = st.slider(
        "New tokens to generate", min_value=128, max_value=1024, value=512, step=64
    )
    temperature = st.slider(
        "Temperature", min_value=0.2, max_value=1.5, value=0.9, step=0.05
    )
    top_k = st.slider("Top-k sampling", min_value=8, max_value=128, value=32, step=8)
    top_p = st.slider(
        "Top-p sampling", min_value=0.50, max_value=1.0, value=0.95, step=0.05
    )
    seed = st.number_input("Random seed", min_value=0, max_value=2_147_483_647, value=1337)

st.markdown(
    """
    This application uses an existing pretrained **LSTM (Long Short-Term Memory)**
    model to generate piano music in MIDI format.

    - **Generate from scratch:** leave the MIDI primer empty.
    - **Continue a melody:** upload a solo-piano MIDI file. The model uses it as a
      musical prompt and generates a continuation.
    """
)

primer_file = st.file_uploader(
    "Optional MIDI primer (.mid / .midi)",
    type=["mid", "midi"],
    help="For best results, upload a solo-piano MIDI file.",
)

if primer_file:
    st.info(f"Selected primer: {primer_file.name}")

st.divider()

if st.button("Generate music", type="primary", use_container_width=True):
    primer_path = None
    try:
        if primer_file is not None:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mid") as temporary:
                temporary.write(primer_file.getvalue())
                primer_path = Path(temporary.name)

        with st.spinner("Downloading/loading the pretrained LSTM model (first run may take a while)..."):
            model, tokenizer, model_config = get_model_assets()

        with st.spinner("Generating your MIDI composition..."):
            output_path = generate_midi(
                model=model,
                tokenizer=tokenizer,
                output_dir=OUTPUT_DIR,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                seed=int(seed),
                primer_midi=primer_path,
            )

        st.success("Music generated successfully!")
        st.subheader(output_path.name)
        st.write(midi_summary(output_path))
        st.download_button(
            "Download generated MIDI",
            data=output_path.read_bytes(),
            file_name=output_path.name,
            mime="audio/midi",
            use_container_width=True,
        )
        st.caption(
            "The output is a MIDI file (musical note events), not an MP3 recording. "
            "Open it in a DAW or MIDI player to listen."
        )

    except Exception as exc:
        st.error("Music generation failed.")
        message = str(exc)
        if "torch_python.dll" in message or "Code Integrity" in message:
            st.warning(
                "Your local Windows security policy is blocking PyTorch. "
                "Deploy this app to Streamlit Community Cloud to run it in its "
                "separate Linux environment, or have the Windows policy reviewed."
            )
        st.exception(exc)
        st.markdown(
            f"Model repository: [{MODEL_REPO_ID}]"
            f"(https://huggingface.co/{MODEL_REPO_ID})"
        )
    finally:
        if primer_path is not None:
            primer_path.unlink(missing_ok=True)

with st.expander("About the pretrained model"):
    st.markdown(
        f"""
        - **Architecture:** 3-layer LSTM
        - **Model:** pretrained solo-piano symbolic music model
        - **Weights and tokenizer:** downloaded from
          [{MODEL_REPO_ID}](https://huggingface.co/{MODEL_REPO_ID})
        - **Model selected:** `lstm/` checkpoint only; the repository's
          Transformer checkpoint is not used
        - **Inference:** CPU-compatible PyTorch inference
        - **Training:** none in this application
        """
    )

st.caption(
    "Educational project. Please review the model attribution and dataset licence "
    "in README.md before redistribution."
)
