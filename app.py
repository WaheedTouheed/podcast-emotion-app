import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn

BATCH_SIZE = 16


class MLP(nn.Module):
    def __init__(self, input_dim, num_classes, hidden=256, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes))

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading model (only the first time)...")
def load_model():
    ckpt = torch.load("model.pt", map_location="cpu", weights_only=True)

    if ckpt["kind"] == "mlp":
        classifier = MLP(len(ckpt["mean"]), len(ckpt["classes"]))
        classifier.load_state_dict(ckpt["state"])
    else:
        weight = ckpt["state"]["weight"]
        classifier = nn.Linear(weight.shape[1], weight.shape[0])
        classifier.load_state_dict(ckpt["state"])
    classifier.eval()

    tokenizer, encoder = None, None
    if ckpt["embedding"].startswith("XLM-R"):
        from transformers import AutoModel, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained("xlm-roberta-base")
        encoder = AutoModel.from_pretrained("xlm-roberta-base")
        encoder.eval()

    return ckpt, classifier, tokenizer, encoder


def embed(texts, ckpt, tokenizer, encoder):
    if ckpt["embedding"] == "Word2Vec":
        index = {word: i for i, word in enumerate(ckpt["words"])}
        vectors = ckpt["vectors"].float()
        rows = []
        for text in texts:
            ids = [index[w] for w in text.split() if w in index]
            rows.append(vectors[ids].mean(0) if ids else torch.zeros(vectors.shape[1]))
        return torch.stack(rows)

    enc = tokenizer(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
    hidden = encoder(**enc).last_hidden_state
    if ckpt["embedding"] == "XLM-R CLS":
        return hidden[:, 0]
    mask = enc["attention_mask"].unsqueeze(-1).float()
    return (hidden * mask).sum(1) / mask.sum(1)


def predict(texts):
    ckpt, classifier, tokenizer, encoder = load_model()
    progress = st.progress(0.0, text="Predicting...")
    probabilities = []

    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            x = embed(texts[start:start + BATCH_SIZE], ckpt, tokenizer, encoder)
            x = (x - ckpt["mean"]) / ckpt["std"]
            probabilities.append(torch.softmax(classifier(x), dim=1))
            done = min(start + BATCH_SIZE, len(texts))
            progress.progress(done / len(texts), text=f"Predicted {done} of {len(texts)} clips")

    confidence, index = torch.cat(probabilities).max(dim=1)
    emotions = [ckpt["classes"][i] for i in index.tolist()]
    return emotions, confidence.numpy().round(3)


def read_csv(uploaded):
    try:
        data = pd.read_csv(uploaded, encoding="utf-8-sig")
    except Exception as error:
        st.error(f"Could not read the file as a UTF-8 CSV: {error}")
        st.stop()

    if "transcript" not in data.columns and "human_transcript" in data.columns:
        data = data.rename(columns={"human_transcript": "transcript"})

    missing = [c for c in ["start_s", "transcript"] if c not in data.columns]
    if missing:
        st.error(f"Missing column(s): {', '.join(missing)}. The CSV needs 'start_s' and 'transcript'.")
        st.stop()

    data["start_s"] = pd.to_numeric(data["start_s"], errors="coerce")
    data["transcript"] = data["transcript"].fillna("").astype(str).str.strip()

    usable = data["start_s"].notna() & (data["transcript"] != "")
    if (~usable).any():
        st.warning(f"Skipped {(~usable).sum()} row(s) with an empty transcript or invalid start_s.")
    data = data[usable].sort_values("start_s").reset_index(drop=True)

    if data.empty:
        st.error("No usable rows found in this file.")
        st.stop()
    return data


def plot_trends(data, classes, colors):
    bins = (data["start_s"] // 300).astype(int)
    shares = pd.crosstab(bins, data["emotion"], normalize="index")
    shares = shares.reindex(columns=[c for c in classes if c in shares.columns])
    shares.index = [f"{b * 5}-{b * 5 + 5}" for b in shares.index]

    fig, ax = plt.subplots(figsize=(10, 4))
    shares.plot(kind="bar", stacked=True, ax=ax, color=[colors[c] for c in shares.columns], width=0.9)
    ax.set_xlabel("Minutes")
    ax.set_ylabel("Share of clips")
    ax.set_ylim(0, 1)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    return fig


def plot_timeline(data, classes, colors):
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = {c: i for i, c in enumerate(classes)}
    ax.scatter(data["start_s"] / 60, data["emotion"].map(positions),
               c=[colors[e] for e in data["emotion"]], s=20)
    ax.set_yticks(range(len(classes)))
    ax.set_yticklabels(classes)
    ax.set_xlabel("Minutes")
    ax.grid(alpha=0.3)
    return fig


st.title("Urdu Podcast Emotion Analyzer")
st.write("Upload the CSV of one transcribed episode with the columns `start_s` and `transcript`.")

uploaded = st.file_uploader("Episode CSV", type="csv")
if uploaded is None:
    st.stop()

data = read_csv(uploaded)
ckpt = load_model()[0]
st.caption(f"Model: {ckpt['name']} ({ckpt['embedding']}), trained on {ckpt['labels']} labels")

key = (uploaded.name, uploaded.size, int(pd.util.hash_pandas_object(data).sum()))
if st.session_state.get("key") != key:
    start_time = time.time()
    emotions, confidence = predict(data["transcript"].tolist())
    st.session_state.update(key=key, emotions=emotions, confidence=confidence,
                            seconds=time.time() - start_time)

data["emotion"] = st.session_state["emotions"]
data["confidence"] = st.session_state["confidence"]
st.success(f"{len(data)} clips processed in {st.session_state['seconds']:.1f} seconds")

classes = ckpt["classes"]
colors = {c: plt.cm.tab20(i) for i, c in enumerate(classes)}

st.subheader("Predicted emotion for every clip")
table = data[["start_s", "transcript", "emotion", "confidence"]]
st.dataframe(table, width="stretch")
st.download_button("Download predictions as CSV", table.to_csv(index=False).encode("utf-8-sig"),
                   "predictions.csv", "text/csv")

st.subheader("Emotion trends (5 minute bins)")
st.pyplot(plot_trends(data, classes, colors))

st.subheader("Emotion timeline")
st.pyplot(plot_timeline(data, classes, colors))
