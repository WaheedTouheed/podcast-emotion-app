# Urdu Podcast Emotion Analyzer

A Streamlit app that predicts the emotion of each clip in a transcribed Urdu podcast episode.

## Input
A CSV file with these columns:
- `start_s`: start time of the clip in seconds
- `transcript`: Urdu text of the clip

## Output
- Predicted emotion for every clip (downloadable as CSV)
- Emotion trends in 5 minute bins
- Emotion timeline of the episode

## Files
- `app.py`: app code
- `model.pt`: trained model weights
- `requirements.txt`: required libraries

## Run locally
pip install -r requirements.txt
streamlit run app.py

No course data, audio or labels are included in this repository.
