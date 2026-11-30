"""Application and pretrained-model configuration."""

APP_NAME = "Music Generation using RNN"

# The repository contains both LSTM and Transformer checkpoints.
# This application deliberately downloads and uses only the LSTM checkpoint.
MODEL_REPO_ID = "knkrc26/piano-music-transformer"
MODEL_SUBDIRECTORY = "lstm"
TOKENIZER_FILENAME = "tokenizer.json"
MODEL_CONFIG_FILENAME = "config.json"
MODEL_WEIGHTS_FILENAME = "model.safetensors"

# The upstream model was trained on MAESTRO v3 solo-piano MIDI data.
DEFAULT_TEMPERATURE = 0.9
DEFAULT_TOP_K = 32
DEFAULT_TOP_P = 0.95
