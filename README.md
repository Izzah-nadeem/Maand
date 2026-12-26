# ماند (Maand) — Y2K CD Music Recommender

A Data Mining Theory + Lab project built by **Ayman, Manahil, Izzah, and Nabiha**.

## Core Algorithm
- **Item-Item Collaborative Filtering** (centered cosine / Pearson-style similarity)
- **Popularity Baseline** evaluated via Leave-One-Out **RMSE**

## Real Data Source (No Manual Download Needed)
On first launch, `app.py` connects directly to the **Hugging Face Dataset Server API** (`maharshipandya/spotify-tracks-dataset`, 114,000 rows), pulls a balanced slice of real tracks across genres, and caches them to `data/songs_catalog.csv` so subsequent runs are instant and offline-safe.

- 30-second audio previews and album art are fetched on click from the public **iTunes Search API**.
- `data/ratings.csv` stores the sparse rating matrix for the 4 group members (**Ayman, Manahil, Izzah, Nabiha**).

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
Push this folder to a public GitHub repository and deploy `app.py` on [share.streamlit.io](https://share.streamlit.io).
