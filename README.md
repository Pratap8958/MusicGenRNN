# Music Generation using RNN

A Streamlit application that generates symbolic piano music using a **pretrained
three-layer LSTM (Long Short-Term Memory) network**. It downloads the published
LSTM checkpoint and its matching REMI+BPE tokenizer from Hugging Face, runs
autoregressive inference with PyTorch, and exports the result as a MIDI file.

**No model training is performed by this project.** It does not train, fine-tune,
or update the pretrained weights.

## Features

- Pretrained LSTM checkpoint — no training dataset or training loop is required.
- Streamlit interface for interactive music generation.
- Generate from scratch or continue an uploaded solo-piano MIDI primer.
- Temperature, top-k and top-p sampling controls.
- Download generated compositions as standard MIDI files.
- CPU inference; no CUDA GPU is required.
- Downloads the LSTM checkpoint and matching tokenizer on first run and caches
  them through the Hugging Face Hub cache.

## Pretrained model

This project uses the **LSTM checkpoint** from:

- Hugging Face: https://huggingface.co/knkrc26/piano-music-transformer
- Source repository: https://github.com/knkrc/piano-music-transformer

The model card describes two pretrained symbolic piano models. This application
uses only the `lstm/` directory and does not load the Transformer checkpoint.

| Property | Value |
|---|---|
| Architecture | 3-layer LSTM |
| Hidden size | 512 |
| Embedding size | 512 |
| Parameters | Approximately 8.40 million |
| Tokenization | MidiTok REMI with BPE |
| Vocabulary | 4096 tokens |
| Training corpus | MAESTRO v3 solo-piano MIDI |
| Inference framework | PyTorch |
| Training in this application | None |

The checkpoint and tokenizer must be used together. The application downloads:

```text
lstm/
├── config.json
└── model.safetensors

tokenizer.json
```

The model is an existing pretrained model. It is not the model from the original
Colab notebook and it is not Google's Magenta Melody RNN. The old Magenta `.mag`
bundles and `melody_rnn_generate` command are not used.

### Known model limitations

- The model is trained for solo piano, not arbitrary multi-instrument arrangements.
- It generates symbolic MIDI note events, not recorded audio.
- Unprompted generation can sometimes stop early. Uploading a short solo-piano
  MIDI primer generally gives the LSTM a stronger musical context.
- The upstream model card reports that the LSTM is locally coherent but can be
  structurally weak over long passages. Review the generated MIDI before use.

## Project structure

```text
Music-Generation-using-RNN/
│
├── app.py                  # Streamlit UI and user interaction
├── requirements.txt        # Runtime dependencies
├── README.md               # Project documentation
├── NOTICE.md               # Pretrained model and dataset attribution
├── .gitignore              # Excludes environments and generated outputs
│
├── src/
│   ├── __init__.py
│   ├── config.py           # Hugging Face repository and model file names
│   ├── model.py            # LSTM architecture matching the checkpoint
│   ├── generator.py        # Model download, tokenization and inference
│   └── midi_utils.py       # MIDI metadata and summary
│
└── outputs/
    └── .gitkeep            # Generated MIDI files are not committed
```

### File responsibilities

| File | Purpose |
|---|---|
| `app.py` | Builds the Streamlit interface, collects sampling settings, accepts an optional MIDI primer and provides downloads. |
| `requirements.txt` | Lists the packages needed for deployment and inference. |
| `src/config.py` | Defines the Hugging Face repository ID and checkpoint/tokenizer paths. |
| `src/model.py` | Defines the three-layer LSTM with the same layer names and configuration as the published checkpoint. |
| `src/generator.py` | Downloads the checkpoint, loads the tokenizer, samples tokens autoregressively and writes MIDI output. |
| `src/midi_utils.py` | Reads a generated MIDI file and reports duration, note count, instruments and pitch range. |
| `outputs/` | Receives generated MIDI files while the app is running. |

There is deliberately no `models/` folder in the Git repository. The pretrained
weights are downloaded from Hugging Face into its runtime cache. There is also no
training script, dataset, notebook, Magenta bundle, compiled Python cache or
virtual-environment folder in this release.

## How the application works

```text
User opens Streamlit application
             |
             v
User chooses generation settings
             |
             v
Optional solo-piano MIDI primer
             |
             v
Download LSTM weights + matching REMI/BPE tokenizer
             |
             v
Build the matching three-layer LSTM architecture
             |
             v
Load pretrained safetensors weights
             |
             v
Autoregressive next-token sampling
             |
             v
Decode tokens with the matching MidiTok tokenizer
             |
             v
Write MIDI file and provide download
```

### 1. Model download

The first generation downloads the model configuration, safetensors checkpoint
and tokenizer from Hugging Face. Streamlit caches the loaded model for subsequent
interactions in the same running app.

### 2. MIDI tokenization

The published model uses a REMI tokenizer with a BPE vocabulary. An uploaded MIDI
primer is normalized to a single piano track and encoded with the exact tokenizer
downloaded alongside the checkpoint.

### 3. LSTM inference

The model predicts the next token from the current token sequence. The generator
samples from the output distribution and feeds each sampled token back into the
LSTM while carrying its recurrent hidden and cell states.

### 4. MIDI decoding

The generated token sequence is decoded with the matching MidiTok tokenizer and
written to `outputs/`. The Streamlit UI then displays basic MIDI information and
provides a download button.

## Run locally

### Requirements

- Python 3.13
- Internet connection for the first model download
- A CPU-capable machine
- Git (optional, for version control)

### Windows PowerShell

Open PowerShell in the project directory:

```powershell
py -3.13 -m venv .env
.\.env\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually:

```text
http://localhost:8501
```

If your Windows installation blocks PyTorch DLLs through an Application Control
or Code Integrity policy, the local app may not be able to import PyTorch. This is
a Windows policy issue, not a reason to disable security controls. Use an approved
PyTorch installation or run the app on Streamlit Community Cloud.

## Deploy to Streamlit Community Cloud

This project is prepared for GitHub and Streamlit Community Cloud.

### 1. Upload the project to GitHub

Extract the ZIP archive, open a terminal in the extracted folder and run:

```bash
git init
git add .
git commit -m "Initial commit: pretrained LSTM music generation app"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Music-Generation-using-RNN.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and create the repository on
GitHub before pushing.

Do not commit `.env`, `.venv`, generated MIDI files or downloaded model weights.

### 2. Create the Streamlit app

1. Open https://share.streamlit.io/
2. Sign in with GitHub.
3. Select **Create app**.
4. Select the repository you just pushed.
5. Select branch `main`.
6. Set the main file path to `app.py`.
7. Open **Advanced settings**.
8. Select **Python 3.13**.
9. Deploy.

### 3. First startup

The first model load needs an internet connection and downloads the LSTM checkpoint
and tokenizer from Hugging Face. Allow the first startup to finish. Later reruns
within the same app process reuse the cached model.

Streamlit Community Cloud has finite memory, CPU and storage resources. This
model is approximately 8.4 million parameters, but model download, tokenizer
initialization and inference still require runtime memory. If deployment fails,
inspect the Streamlit app logs for the actual dependency, memory or download error.

Generated files are stored in the app's runtime filesystem. Download your MIDI
file before the app restarts; do not treat the Streamlit filesystem as permanent
file storage.

## Using the app

### Generate from scratch

1. Open the deployed app.
2. Leave the MIDI primer empty.
3. Set the number of new tokens and sampling parameters.
4. Click **Generate music**.
5. Download the generated `.mid` file.

Starting from scratch can sometimes produce a short output because the model may
predict an end-of-sequence token early.

### Continue a MIDI melody

1. Prepare a solo-piano `.mid` or `.midi` file.
2. Upload it in the MIDI primer field.
3. Set generation parameters.
4. Click **Generate music**.
5. Download the MIDI continuation.

The app merges non-drum tracks into one piano track before tokenization. The
checkpoint was trained on solo piano, so multi-instrument arrangements are not
the intended input.

## Generation parameters

| Parameter | Description |
|---|---|
| New tokens | Maximum number of additional tokens to sample. More tokens generally produce a longer continuation, but not a fixed duration. |
| Temperature | Controls randomness. Lower values are more conservative; higher values increase variation. |
| Top-k | Restricts sampling to the highest-scoring `k` token choices. |
| Top-p | Restricts sampling to the smallest high-probability set whose cumulative probability reaches the selected threshold. |
| Random seed | Makes sampling repeatable for the same runtime, model and input. |

Token count is not the same as bars, seconds or notes. REMI/BPE tokens can represent
different musical events and event sequences.

## Output format

The application produces `.mid` files. MIDI contains symbolic note events such
as pitch, start time, duration and velocity; it is not an audio recording.

To listen to a generated file:

1. Download the MIDI.
2. Open it in a MIDI-compatible DAW or notation application such as REAPER, LMMS
   or MuseScore.
3. Assign a piano instrument or soundfont.
4. Play the MIDI or export it to WAV/MP3 from the DAW.

## Troubleshooting

### Model download fails

Check the Streamlit logs and confirm that the app can access Hugging Face:

https://huggingface.co/knkrc26/piano-music-transformer

The model is public, so an access token should not normally be required.

### Tokenizer/model vocabulary mismatch

The model and tokenizer must come from the same repository revision. Do not
replace `tokenizer.json` with a tokenizer from another model.

### `torch_python.dll` blocked on Windows

Windows Code Integrity can block a local PyTorch DLL under an Application Control
policy. This application does not attempt to bypass that policy. Use an
administrator-approved installation or deploy to Streamlit Community Cloud,
which runs in a separate Linux environment.

### Generated MIDI has no notes or is very short

Try a different random seed, a higher token budget, or upload a short solo-piano
MIDI primer. The upstream model card notes that unprompted generations can end
early.

### Streamlit app starts but generation fails

Read the full exception in the Streamlit logs. Common causes include an incomplete
model download, a checkpoint/tokenizer mismatch, insufficient memory, or an
incompatible dependency version.

## Academic project description

**Project title:** Music Generation using Recurrent Neural Networks (RNN)

**Objective:** Generate symbolic piano music using a pretrained recurrent neural
network without training a new model.

**Methodology:** A pretrained three-layer LSTM language model predicts successive
REMI+BPE music tokens. The generated token sequence is decoded into MIDI using
the matching tokenizer. An optional MIDI primer can condition the continuation.

**Technologies:** Python 3.13, PyTorch, Streamlit, Hugging Face Hub, MidiTok,
Symusic, PrettyMIDI and MIDI.

**Model training:** No training or fine-tuning is carried out by this application.
It loads the published pretrained LSTM weights.

## Attribution and licensing

Please read [NOTICE.md](NOTICE.md) before redistributing the project or using
generated material commercially.

- Upstream code and model weights are identified as MIT-licensed by the model card.
- The model was trained on MAESTRO v3, which is distributed under
  CC BY-NC-SA 4.0. The dataset licence is separate from the code and checkpoint
  licence.
- This repository is an educational application and inference wrapper.

## References

1. Pretrained checkpoint and model card:
   https://huggingface.co/knkrc26/piano-music-transformer
2. Upstream implementation:
   https://github.com/knkrc/piano-music-transformer
3. MidiTok documentation:
   https://miditok.readthedocs.io/
4. PyTorch documentation:
   https://pytorch.org/docs/
5. Streamlit Community Cloud:
   https://docs.streamlit.io/deploy/streamlit-community-cloud
