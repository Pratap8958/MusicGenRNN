# Music Generation using RNN

A Streamlit application for generating symbolic solo-piano music with a published
pretrained **three-layer LSTM**. The application downloads the LSTM checkpoint and
its matching MidiTok REMI+BPE tokenizer from Hugging Face, performs autoregressive
inference with PyTorch, and exports a MIDI file.

**No training or fine-tuning is performed by this application.**

## Features

- Uses an existing pretrained LSTM checkpoint.
- Generates music from scratch or continues an uploaded solo-piano MIDI primer.
- Temperature, top-k, top-p and random-seed controls.
- Exports standard MIDI files for download.
- CPU inference; no CUDA GPU is required.
- Caches model assets in the running Streamlit process.

## Pretrained model

- Hugging Face: https://huggingface.co/knkrc26/piano-music-transformer
- Upstream source: https://github.com/knkrc/piano-music-transformer
- Selected checkpoint: `lstm/` only
- Architecture described by the model card: 3-layer LSTM, hidden size 512,
  tied embedding/output weights
- Tokenizer: MidiTok REMI with BPE and a 4096-token vocabulary
- Training corpus: MAESTRO v3 solo-piano performances

The required model files are downloaded on first use:

```text
Hugging Face repository
├── lstm/
│   ├── config.json
│   └── model.safetensors
└── tokenizer.json
```

The Transformer checkpoint is not downloaded or used. The checkpoint and tokenizer
must come from the same repository revision. The project pins MidiTok 3.0.6 because
the decoding code uses that version's `TokSequence` BPE API.

## Project structure

```text
Music-Generation-using-RNN/
├── app.py                  # Streamlit interface and download interaction
├── requirements.txt        # Runtime dependencies (MidiTok pinned to 3.0.6)
├── README.md               # Setup, usage and architecture documentation
├── NOTICE.md               # Upstream model and dataset attribution
├── .gitignore              # Excludes environments and generated MIDI files
├── src/
│   ├── __init__.py
│   ├── config.py           # Hugging Face repository and model file names
│   ├── model.py            # LSTM architecture matching the published checkpoint
│   ├── generator.py        # Download, inference, token decoding and MIDI export
│   └── midi_utils.py       # Reads MIDI metadata for the UI
└── outputs/
    └── .gitkeep            # Keeps the output directory in Git
```

### What each file does

| File | Responsibility |
|---|---|
| `app.py` | Builds the Streamlit UI, accepts optional MIDI input, calls the generator and provides the download. |
| `src/config.py` | Stores the Hugging Face repository ID and checkpoint filenames. |
| `src/model.py` | Defines the LSTM layers and forward pass used to load the pretrained state dictionary. |
| `src/generator.py` | Downloads assets, encodes a primer, samples tokens, expands BPE IDs, decodes REMI tokens and writes MIDI. |
| `src/midi_utils.py` | Parses the output MIDI and reports duration, note count, instruments and pitch range. |
| `requirements.txt` | Lists the packages required by the app. |
| `NOTICE.md` | Records upstream model and dataset attribution. |

The model weights are not included in this ZIP. They are downloaded from Hugging
Face at runtime and cached by `huggingface_hub`. No training dataset, training
script, Magenta bundle, Transformer weights, notebook, virtual environment or
Python bytecode is included.

## How generation works

1. Streamlit collects the generation parameters and optional MIDI primer.
2. The application downloads `lstm/config.json`, `lstm/model.safetensors` and
   `tokenizer.json` from the model repository.
3. `src/model.py` constructs the LSTM and loads the pretrained safetensors weights.
4. If a primer is supplied, it is normalized to one piano track and encoded with
   the same REMI+BPE tokenizer.
5. The LSTM predicts one token at a time while carrying its recurrent hidden and
   cell states forward.
6. MidiTok expands the generated BPE IDs, completes the token sequence and decodes
   the REMI stream to a Symusic score in memory.
7. The score is serialized to MIDI bytes and written atomically by Python, avoiding
   MidiTok/Symusic's direct path-writing step.
8. Streamlit displays a MIDI summary and offers the file for download.

## Run locally on Windows

Python 3.13 is the recommended environment for this release. An internet
connection is required for the first model download.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If Windows Application Control or Code Integrity blocks a PyTorch DLL, do not
disable security controls to work around it. Use an approved PyTorch installation
or deploy to Streamlit Community Cloud, which runs the application in its own
Linux environment.

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and upload the extracted project folder.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Create a new app and select your repository and `main` branch.
4. Set **Main file path** to `app.py`.
5. In Advanced settings, select Python 3.13 (recommended for this release).
6. Deploy and wait for dependency installation and the first model download.

Example Git commands from the extracted project directory:

```bash
git init
git add .
git commit -m "Initial commit: pretrained LSTM music generation"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Music-Generation-using-RNN.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username. Do not commit `.venv`, `.env`,
secrets, generated MIDI files or downloaded model weights.

The first model load downloads the checkpoint and tokenizer. Streamlit Community
Cloud has finite memory, CPU and storage resources. Generated files live in the
app's temporary runtime filesystem; download your MIDI before the app restarts.

## Using the application

### Generate from scratch

1. Leave the MIDI primer empty.
2. Adjust the sampling settings in the sidebar.
3. Click **Generate music**.
4. Wait for inference and MIDI decoding to finish.
5. Download the `.mid` file.

Unprompted generation may stop early because the pretrained model learned end-of-
sequence behavior from its training data. This is a property of the checkpoint,
not necessarily an application failure.

### Continue a MIDI file

1. Upload a short solo-piano `.mid` or `.midi` file.
2. Choose generation settings.
3. Click **Generate music**.
4. Download the continuation.

The primer is normalized to a single piano track. Non-drum tracks are merged;
drum tracks are ignored. The model is not designed for arbitrary multi-instrument
arrangements.

## Sampling controls

| Setting | Effect |
|---|---|
| New tokens | Maximum number of additional tokens sampled. |
| Temperature | Controls randomness; lower values are more conservative. |
| Top-k | Restricts sampling to the k highest-scoring tokens. |
| Top-p | Restricts sampling to a probability-mass nucleus. |
| Random seed | Makes the sampling sequence repeatable for the same runtime and settings. |

## Troubleshooting

### Model download or loading fails

Check the Streamlit Cloud logs and confirm that the Hugging Face repository is
reachable. The model configuration, safetensors file and tokenizer must all be
available from the same repository revision.

### Tokenizer/model vocabulary mismatch

The application checks that the tokenizer vocabulary length matches the model's
configured vocabulary size. Do not replace the tokenizer independently of the
checkpoint.

### MIDI decoding fails

This release pins `miditok==3.0.6`. The generator explicitly expands BPE token IDs,
completes the `TokSequence`, and passes a list containing that sequence to REMI's
decoder. It decodes to a Symusic score in memory and writes `dumps_midi()` bytes
with Python rather than passing a filesystem path into `tokenizer.decode()`. This
avoids the hosted `RuntimeError: File not found` raised by the direct Symusic
`dump_midi()` path in the affected runtime. If you change MidiTok or Symusic,
review their `TokSequence`, `decode()` and MIDI serialization APIs first.

### Generated MIDI contains no notes

Try another random seed or upload a short solo-piano MIDI primer. The application
checks the decoded file and reports an error if it contains no note events.

### Streamlit runs a different Python version

Check the Python version selected in the app's deployment settings, then reboot or
redeploy after changing it. The Python version shown in the runtime logs is the
version actually running the app.

## Limitations

- The model generates symbolic MIDI note events, not audio or MP3 files.
- It is a solo-piano model, not a general multi-instrument composer.
- Long-range musical form may be weak; review the generated composition.
- The model's training data has its own licence, separate from the model code and
  weights. See `NOTICE.md` before redistribution or commercial use.

## Licence and attribution

This project is an educational inference wrapper. Refer to `NOTICE.md` and the
upstream model card for current licensing and attribution details.
