"""
Music Generation using RNN
--------------------------
Streamlit application for generating MIDI music
using a pretrained LSTM model.
"""

from pathlib import Path
import tempfile

import streamlit as st

from src.generator import (
    load_pretrained_assets,
    generate_midi,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Music Generation using RNN",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 0.3rem;
    }

    .subtitle {
        text-align: center;
        color: gray;
        margin-bottom: 2rem;
    }

    .section-title {
        font-size: 1.3rem;
        font-weight: 600;
        margin-top: 1rem;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# LOAD PRETRAINED MODEL
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_model():
    """Load and cache the pretrained LSTM and tokenizer."""

    return load_pretrained_assets()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🎵 Music Generation using RNN</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Generate original piano music using a pretrained '
    'LSTM neural network.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("🎛️ Generation Settings")

st.sidebar.markdown(
    "Customize the generated music."
)

max_new_tokens = st.sidebar.slider(
    "Generation Length",
    min_value=128,
    max_value=2048,
    value=512,
    step=128,
    help="Controls how many new tokens the model generates.",
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.1,
    max_value=2.0,
    value=0.9,
    step=0.1,
    help="Higher values produce more varied music.",
)

top_k = st.sidebar.slider(
    "Top-K Sampling",
    min_value=1,
    max_value=100,
    value=32,
    help="Limits token selection to the most likely candidates.",
)

top_p = st.sidebar.slider(
    "Top-P Sampling",
    min_value=0.1,
    max_value=1.0,
    value=0.95,
    step=0.05,
    help="Controls nucleus sampling.",
)

seed = st.sidebar.number_input(
    "Random Seed",
    min_value=0,
    max_value=999999,
    value=1337,
    step=1,
)

st.sidebar.divider()

st.sidebar.caption(
    "Powered by Python, PyTorch, MidiTok, "
    "Hugging Face and Streamlit."
)


# --------------------------------------------------
# MAIN CONTENT
# --------------------------------------------------

left_column, right_column = st.columns(
    [1.2, 1]
)


# --------------------------------------------------
# MIDI PRIMER UPLOAD
# --------------------------------------------------

with left_column:

    st.subheader("🎹 MIDI Input")

    st.write(
        "Optionally upload an existing MIDI file. "
        "The model will use it as a musical starting point."
    )

    uploaded_file = st.file_uploader(
        "Upload a MIDI file",
        type=["mid", "midi"],
        help="Supported formats: .mid and .midi",
    )

    primer_path = None

    if uploaded_file is not None:

        try:
            # Save uploaded MIDI temporarily.
            with tempfile.NamedTemporaryFile(
                suffix=".mid",
                delete=False,
            ) as temporary_file:

                temporary_file.write(
                    uploaded_file.getvalue()
                )

                primer_path = Path(
                    temporary_file.name
                )

            st.success(
                f"Uploaded: {uploaded_file.name}"
            )

        except Exception as error:

            st.error(
                f"Could not process uploaded MIDI: {error}"
            )

            primer_path = None


# --------------------------------------------------
# GENERATION INFORMATION
# --------------------------------------------------

with right_column:

    st.subheader("⚙️ Generation Information")

    st.info(
        """
        **Model:** Pretrained LSTM

        **Tokenizer:** REMI

        **Framework:** PyTorch

        **Output:** MIDI

        **Training:** No additional training required
        """
    )

    st.write("**Generation parameters**")

    st.write(f"- Maximum tokens: {max_new_tokens}")
    st.write(f"- Temperature: {temperature}")
    st.write(f"- Top-K: {top_k}")
    st.write(f"- Top-P: {top_p}")
    st.write(f"- Random seed: {seed}")


st.divider()


# --------------------------------------------------
# MODEL STATUS
# --------------------------------------------------

st.subheader("🧠 Model Status")

if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False

if st.button(
    "Load Pretrained Model",
    use_container_width=True,
):

    try:
        with st.spinner(
            "Downloading and loading pretrained model..."
        ):

            model, tokenizer, model_config = get_model()

            st.session_state.model = model
            st.session_state.tokenizer = tokenizer
            st.session_state.model_config = model_config
            st.session_state.model_loaded = True

        st.success(
            "Pretrained model loaded successfully!"
        )

    except Exception as error:

        st.session_state.model_loaded = False

        st.error(
            f"Model loading failed: {error}"
        )

        st.exception(error)


if st.session_state.model_loaded:

    st.success("Model is ready for music generation.")

else:

    st.warning(
        "Load the pretrained model before generating music."
    )


# --------------------------------------------------
# MUSIC GENERATION
# --------------------------------------------------

st.divider()

st.subheader("🎼 Generate Music")

generate_button = st.button(
    "🎵 Generate Music",
    type="primary",
    use_container_width=True,
    disabled=not st.session_state.model_loaded,
)


if generate_button:

    try:

        model = st.session_state.model
        tokenizer = st.session_state.tokenizer

        with st.spinner(
            "Generating music... Please wait."
        ):

            output_path = generate_midi(
                model=model,
                tokenizer=tokenizer,
                output_dir=OUTPUT_DIR,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                seed=int(seed),
                primer_midi=primer_path,
            )

        st.session_state.generated_file = output_path

        st.success(
            "Music generated successfully!"
        )

    except Exception as error:

        st.error(
            "Music generation failed."
        )

        st.exception(error)

    finally:

        # Remove temporary uploaded MIDI file.
        if primer_path is not None:

            try:
                primer_path.unlink(
                    missing_ok=True
                )

            except OSError:
                pass


# --------------------------------------------------
# GENERATED MUSIC DOWNLOAD
# --------------------------------------------------

if (
    "generated_file" in st.session_state
    and st.session_state.generated_file is not None
):

    output_path = Path(
        st.session_state.generated_file
    )

    if output_path.exists():

        st.divider()

        st.subheader("📥 Your Generated Music")

        st.success(
            f"Generated file: {output_path.name}"
        )

        with open(output_path, "rb") as midi_file:

            st.download_button(
                label="⬇️ Download Generated MIDI",
                data=midi_file.read(),
                file_name=output_path.name,
                mime="audio/midi",
                use_container_width=True,
            )

    else:

        st.warning(
            "The previously generated MIDI file "
            "is no longer available."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:gray;">

    Music Generation using RNN

    <br>

    Developed using Python, PyTorch, LSTM,
    MidiTok and Streamlit.

    </div>
    """,
    unsafe_allow_html=True,
)