🎙️ AI Podcast Summarizer & Topic Mapper

Tagline: “Turn hours of podcasts into a 5‑minute digest with smart topic maps.”
End‑to‑end project: ingest podcast transcripts → topic modeling (LDA) → chapter timelines → extractive highlights → interactive Streamlit UI → exportable JSON.
Windows‑first paths and scripts are provided.

✨ Features

Upload / Paste podcast transcripts (This American Life aligned JSON supported).

Topic Modeling with scikit‑learn LDA (no GPU required).

Chapter Timeline from chunked topic spans.

Extractive Highlights (TF‑IDF top sentences).

Interactive UI (Streamlit): view chapters, highlights, and a chunk×topic heatmap.

Artifacts: pkl, h5, json, yaml saved for reuse.

Batch prediction from TAL‑style JSON.

Diagnostics: Accuracy‑like purity curve and Heatmap images.

🗂️ Project Layout (Windows)
C:\Users\sagni\Downloads\AI Podcast Summarizer\
│
├─ archive\
│  ├─ train-transcripts-aligned.json
│  ├─ valid-transcripts-aligned.json
│  ├─ test-transcripts-aligned.json
│  ├─ full-speaker-map.json
│  ├─ README.txt
│  └─ download_page_snapshot.html
│
├─ podcast_topic_model.pkl         # vectorizer + LDA + config (created by build cell)
├─ podcast_topics.h5               # matrices + ids/titles (created by build cell)
├─ podcast_summaries.json          # per-episode chapters & highlights (created by build cell)
├─ podcast_config.yaml             # run/config metadata (created by build cell)
│
├─ Accuracy.png                    # diagnostic curve (optional)
├─ Heatmap.png                     # episodes×topics heatmap (optional)
│
├─ predictions\                    # Streamlit/API predictions saved here
│    ├─ <EpisodeTitle>_<ts>.json
│    └─ <EpisodeTitle>_<ts>_heatmap.png
│
├─ streamlit_app.py                # UI (run with `streamlit run`)
└─ run_streamlit.py                # Windows/Jupyter-safe launcher

📦 Requirements
pip install numpy pandas scikit-learn tqdm h5py pyyaml matplotlib streamlit


Optional (not used in this baseline): spaCy / transformers / Whisper can be added later for ASR and abstractive summaries.

📥 Dataset

This American Life – Transcripts (aligned) (Kaggle).
Place the JSON files in:

C:\Users\sagni\Downloads\AI Podcast Summarizer\archive\


We support array JSON, JSONL, and dict‑mapped variants; non‑dict rows are ignored safely.

🛠️ Build Artifacts (One‑time)

Run the “build artifacts” notebook cell I provided earlier (the robust loader version).
That cell will read the three aligned JSONs and save:

podcast_topic_model.pkl

podcast_topics.h5

podcast_summaries.json

podcast_config.yaml

It also prints a preview of the first episode’s chapters and highlights.

If you need the cell again, let me know—I’ll paste it verbatim.

📊 Diagnostics (optional)

Create the dominant-topic purity curve and the episodes×topics heatmap:

Accuracy.png — sorted max topic probability per episode (a proxy for “clean topic focus”).

Heatmap.png — episodes × topics distribution for quick eyeballing.

I already gave you the single cell that produces both images and saves them in the project root.

▶️ Run the App
Option A — Recommended (separate process)

Save the UI file as:

C:\Users\sagni\Downloads\AI Podcast Summarizer\streamlit_app.py


Launch from terminal:

cd "C:\Users\sagni\Downloads\AI Podcast Summarizer"
streamlit run streamlit_app.py


Browser opens at http://localhost:8501

Option B — Jupyter‑safe launcher (Windows)

If you’re in Jupyter and got “missing ScriptRunContext” warnings:

Save launcher:

C:\Users\sagni\Downloads\AI Podcast Summarizer\run_streamlit.py


Run:

python "C:\Users\sagni\Downloads\AI Podcast Summarizer\run_streamlit.py"

🖱️ Using the Streamlit UI

Paste Transcript tab: enter title + full text → Summarize & Map Topics.

Upload JSON tab: choose a TAL‑style JSON → set a limit (# episodes) → Process JSON.

View:

Highlights (top TF‑IDF sentences).

Chapters table (start/end chunks with ~word offsets and topic terms).

Heatmap (chunks × topics).

Download JSON result or pick it later from predictions\.

🤖 Programmatic Prediction (no UI)

Use the Prediction cell I provided:

Input single transcript (title + text) → JSON + PNG (optional).

Or batch from a JSON file (aligned format) with predict_from_json_file(...).

Outputs are saved under predictions\.

⚙️ Configuration Knobs
Setting	Where	Default	Notes
N_TOPICS	build cell	12	Number of latent topics in LDA
CHUNK_WORDS	build & UI	300	Words per chunk before topic assignment
TOP_TERMS_PER_TOPIC	build cell	15	How many top words to display per topic
HIGHLIGHTS_PER_EPISODE	build & UI	4	# of extractive sentences
MIN_DF / MAX_DF	build cell	5 / 0.4	Vocabulary pruning for CountVectorizer

Tweak, rebuild artifacts, then re‑run the app.

🧠 How It Works

Ingest TAL aligned JSON → clean & join utterances/tokens to transcript text.

Chunk each episode into ~CHUNK_WORDS.

Topic Modeling

Build BoW with stopword removal and df thresholds.

Fit LDA on episode‑level texts → doc_topic mixtures.

Infer chunk‑level topic mixtures → topic per chunk → merge contiguous spans into chapters.

Summarization (extractive)

TF‑IDF on sentences → pick top‑K as Highlights.

Save Artifacts and render UI.

You can later swap in BERTopic or transformer summarizers (BART/PEGASUS) and Whisper ASR to accept raw audio.

🧪 Quality Checks

Purity curve (Accuracy.png): closer to 1.0 ⇒ a single topic dominates a given episode.

Heatmap (Heatmap.png): look for clear bands/clusters; noisy scatter suggests either too many topics or poor chunk size.

🧯 Troubleshooting

Streamlit “missing ScriptRunContext”
You ran inside Jupyter. Use:

streamlit run streamlit_app.py


or:

python run_streamlit.py


App not found in launcher
Ensure streamlit_app.py is saved exactly at:

C:\Users\sagni\Downloads\AI Podcast Summarizer\streamlit_app.py


(check file extension is .py, not .txt).

No transcripts found
Verify the three JSONs are in archive\ and not empty/corrupted.

Out of memory on very large corpora
Reduce MAX_EPISODES (in the build cell), increase MIN_DF, or decrease N_TOPICS.

Weird chapters
Adjust CHUNK_WORDS (e.g., 200–400) or reduce N_TOPICS (8–10).
![Confusion Matrix Heatmap](Heatmap.png)
🚀 Roadmap

Whisper transcription for audio upload.

BERTopic for contextual topics and topic merging.

Abstractive summarization (BART/PEGASUS).

Topic graph (PyVis) with cross‑episode exploration.

Multi‑language support and speaker diarization overlays.
Author

SAGNIK PATRA
