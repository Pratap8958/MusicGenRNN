# Model and dataset attribution

This project uses the **LSTM checkpoint** published in the Hugging Face repository:

- Model: https://huggingface.co/knkrc26/piano-music-transformer
- Source code: https://github.com/knkrc/piano-music-transformer
- The upstream model card identifies the code and published weights as MIT licensed.

The upstream repository also contains a Transformer checkpoint. This application
requests only the `lstm/` configuration and weights, plus the shared tokenizer.

The upstream model was trained on MAESTRO v3. The model card identifies the MAESTRO
dataset as CC BY-NC-SA 4.0. That dataset licence is separate from the MIT licence
for the upstream code and weights. Review the relevant licences before commercial
use or redistribution.

This repository is an independent educational Streamlit inference interface. It
does not claim ownership of the pretrained model or its training dataset.
