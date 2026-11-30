# Model and code attribution

This project uses the **LSTM checkpoint** published by Kaan (Hugging Face user
`knkrc26`) in the repository:

- Model repository: https://huggingface.co/knkrc26/piano-music-transformer
- Source code: https://github.com/knkrc/piano-music-transformer
- Upstream code and model weights: MIT License (as stated by the model card).

The model repository contains both an LSTM and a Transformer. This application
downloads and uses only the `lstm/` checkpoint. The Transformer weights are not
used.

The upstream model was trained on MAESTRO v3. The MAESTRO dataset is distributed
under CC BY-NC-SA 4.0 and is separate from the MIT licence for the upstream code
and published weights. Review the dataset terms before using generated material
commercially or redistributing the dataset.

This application is an independent educational Streamlit interface and inference
wrapper. It does not claim ownership of the pretrained checkpoint.
