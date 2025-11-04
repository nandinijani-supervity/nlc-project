## Interactive RNN Music Generator (Streamlit)

### Quickstart

```bash
pip install -r requirements.txt
backend: (to train the model): python train_model.py (this will save a .h5 file in the directory)
frontend: streamlit run streamlit_app.py
```

### Notes
- Audio preview requires a SoundFont (.sf2). Upload it in the sidebar. Otherwise, download the MIDI and play externally.
- Upload a trained model (.h5) to use your network. Without it, a fallback generator is used for demo.
- The app lists up to 5 seed tracks from `Dataset-Music-Generation-Using-RNN/`, `data/`, or `dataset/` folders at project root.

