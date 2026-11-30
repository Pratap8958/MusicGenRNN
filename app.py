"""Streamlit interface for pretrained LSTM symbolic music generation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from src.config import APP_NAME, MODEL_REPO_ID
from src.generator import generate_midi, load_pretrained_assets
from src.midi_utils import midi_summary


# set_page_config must be the first Streamlit command.
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎼",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner=False)
def get_model_assets():
    """Download and cache the pretrained model and its matching tokenizer."""
    return load_pretrained_assets()


st.title("🎼 Music Generation using RNN")
st.caption(
    "Generate symbolic solo-piano music with a pretrained LSTM. "
    "This application performs inference only; it does not train a model."
)

with st.sidebar:
    st.header("Generation settings")
    max_new_tokens = st.slider(
        "New tokens",
        min_value=128,
        max_value=1024,
        value=512,
        step=64,
        help="Maximum number of new tokens sampled by the LSTM.",
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.2,
        max_value=1.5,
        value=0.9,
        step=0.05,
        help="Higher values generally increase variation.",
    )
    top_k = st.slider(
        "Top-k",
        min_value=8,
        max_value=128,
        value=32,
        step=8,
    )
    top_p = st.slider(
        "Top-p",
        min_value=0.50,
        max_value=1.0,
        value=0.95,
        step=0.05,
    )
    seed = st.number_input(
        "Random seed",
        min_value=0,
        max_value=2_147_483_647,
        value=1337,
        step=1,
    )

st.markdown(
    """
    **Generate from scratch:** leave the MIDI primer empty.

    **Continue a melody:** upload a solo-piano MIDI file. The model uses it
    as a prompt and generates a continuation.
    """
)

primer_file = st.file_uploader(
    "Optional MIDI primer (.mid / .midi)",
    type=["mid", "midi"],
    help="A short solo-piano MIDI file is recommended for continuation.",
)

if primer_file is not None:
    st.info(f"Selected primer: {primer_file.name}")

if "generated_file" not in st.session_state:
    st.session_state.generated_file = None

st.divider()

if st.button("🎵 Generate music", type="primary", use_container_width=True):
    temporary_primer: Path | None = None

    try:
        if primer_file is not None:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".mid",
                delete=False,
            ) as temporary_file:
                temporary_file.write(primer_file.getvalue())
                temporary_primer = Path(temporary_file.name)

        with st.spinner(
            "Loading the pretrained LSTM and tokenizer. "
            "The first run may take a little longer..."
        ):
            model, tokenizer, model_config = get_model_assets()

        with st.spinner("Generating and decoding your MIDI composition..."):
            output_path = generate_midi(
                model=model,
                tokenizer=tokenizer,
                output_dir=OUTPUT_DIR,
                max_new_tokens=int(max_new_tokens),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
                seed=int(seed),
                primer_midi=temporary_primer,
            )

        output_path = Path(output_path)
        if not output_path.is_file():
            raise FileNotFoundError(
                "The generator returned a path that does not exist."
            )

        st.session_state.generated_file = str(output_path)
        st.success("Music generated successfully!")

    except Exception as exc:
        st.session_state.generated_file = None
        st.error("Music generation failed. The error details are below.")
        error_text = str(exc)
        if "torch_python.dll" in error_text or "Code Integrity" in error_text:
            st.warning(
                "A Windows Application Control policy appears to be blocking "
                "PyTorch. This is separate from the Streamlit Cloud runtime."
            )
        st.exception(exc)
        st.markdown(
            f"Model repository: [{MODEL_REPO_ID}]"
            f"(https://huggingface.co/{MODEL_REPO_ID})"
        )

    finally:
        if temporary_primer is not None:
            temporary_primer.unlink(missing_ok=True)


# Keep the result visible on subsequent Streamlit reruns.
if st.session_state.generated_file:
    generated_path = Path(st.session_state.generated_file)
    if generated_path.is_file():
        st.divider()
        st.subheader("📥 Generated composition")
        st.write(f"**File:** `{generated_path.name}`")
        st.write(midi_summary(generated_path))
        st.download_button(
            label="Download generated MIDI",
            data=generated_path.read_bytes(),
            file_name=generated_path.name,
            mime="audio/midi",
            use_container_width=True,
        )
        st.caption(
            "This is a MIDI file containing musical note events, not an MP3. "
            "Open it in a DAW or MIDI player to hear the composition."
        )

with st.expander("About the pretrained model"):
    st.markdown(
        f"""
        - **Architecture:** three-layer LSTM
        - **Tokenizer:** MidiTok REMI with BPE
        - **Vocabulary:** 4096 tokens (as described by the model card)
        - **Checkpoint:** `lstm/` directory only
        - **Weights and tokenizer:** [{MODEL_REPO_ID}]
          (https://huggingface.co/{MODEL_REPO_ID})
        - **Inference:** PyTorch on CPU
        - **Training:** no training or fine-tuning in this application
        """
    )

st.caption(
    "Educational project. Review README.md and NOTICE.md for model and dataset attribution."
)
