from pathlib import Path
import pandas as pd
import requests
import streamlit as st
from recommender import build_matrix, compute_rmse_helper, item_similarity, recommend_for_user

st.set_page_config(page_title="ماند // Y2K CD Recommender", layout="wide")

css_file = Path("assets/styles.css")
if css_file.exists():
    st.markdown(f"<style>{css_file.read_text()}</style>", unsafe_allow_html=True)

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
CATALOG_PATH = DATA_DIR / "songs_catalog.csv"
RATINGS_PATH = DATA_DIR / "ratings.csv"

USERS = ["Ayman", "Manahil", "Izzah", "Nabiha"]
HF_API = "https://datasets-server.huggingface.co/rows"
HF_DATASET = "maharshipandya/spotify-tracks-dataset"


@st.cache_data(show_spinner="Fetching real tracks from Hugging Face (114k dataset)...")
def fetch_real_catalog(limit_per_slice: int = 40) -> pd.DataFrame:
    """Pulls real Spotify tracks directly from Hugging Face Dataset Server API."""
    slices = []
    # Grab 2 clean offsets across the dataset for genre variety (80 raw rows -> deduped real tracks)
    for offset in [0, 5000]:
        params = {
            "dataset": HF_DATASET,
            "config": "default",
            "split": "train",
            "offset": offset,
            "length": limit_per_slice,
        }
        res = requests.get(HF_API, params=params, timeout=12)
        res.raise_for_status()
        rows = [item["row"] for item in res.json().get("rows", [])]
        slices.extend(rows)

    df = pd.DataFrame(slices)
    cols = ["track_id", "track_name", "artists", "track_genre", "popularity"]
    df = df[cols].dropna(subset=["track_id", "track_name", "artists"])
    df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)
    return df


def seed_initial_ratings(songs_df: pd.DataFrame) -> pd.DataFrame:
    """Creates a clean initial sparse rating matrix for Ayman, Manahil, Izzah, and Nabiha."""
    ids = songs_df["track_id"].tolist()
    if len(ids) < 20:
        return pd.DataFrame(columns=["user", "track_id", "rating"])

    seed_map = {
        "Ayman": {ids[0]: 5, ids[1]: 4, ids[2]: 5, ids[3]: 4, ids[10]: 5, ids[12]: 5, ids[5]: 2},
        "Manahil": {ids[5]: 5, ids[6]: 5, ids[7]: 4, ids[8]: 5, ids[15]: 4, ids[16]: 5, ids[0]: 2},
        "Izzah": {ids[2]: 4, ids[4]: 5, ids[9]: 5, ids[11]: 5, ids[13]: 4, ids[17]: 4, ids[6]: 1},
        "Nabiha": {ids[1]: 5, ids[3]: 5, ids[10]: 4, ids[14]: 5, ids[16]: 5, ids[18]: 4, ids[11]: 2},
    }
    rows = []
    for user, ratings in seed_map.items():
        for tid, score in ratings.items():
            rows.append({"user": user, "track_id": tid, "rating": float(score)})
    return pd.DataFrame(rows)


def load_data():
    if CATALOG_PATH.exists():
        songs_df = pd.read_csv(CATALOG_PATH)
    else:
        try:
            songs_df = fetch_real_catalog(limit_per_slice=40)
            songs_df.to_csv(CATALOG_PATH, index=False)
        except Exception as exc:
            st.error(f"Could not reach Hugging Face API: {exc}")
            st.stop()

    if RATINGS_PATH.exists():
        ratings_df = pd.read_csv(RATINGS_PATH)
    else:
        ratings_df = seed_initial_ratings(songs_df)
        ratings_df.to_csv(RATINGS_PATH, index=False)

    return songs_df, ratings_df


songs_df, ratings_df = load_data()

if "extra_ratings" not in st.session_state:
    st.session_state.extra_ratings = []

if "media_cache" not in st.session_state:
    st.session_state.media_cache = {}

if "active_track" not in st.session_state:
    st.session_state.active_track = None

if st.session_state.extra_ratings:
    combined_ratings = pd.concat(
        [ratings_df, pd.DataFrame(st.session_state.extra_ratings)],
        ignore_index=True,
    )
else:
    combined_ratings = ratings_df

track_ids = songs_df["track_id"].tolist()
track_lookup = {row["track_id"]: row.to_dict() for _, row in songs_df.iterrows()}
matrix = build_matrix(combined_ratings, track_ids)
sim = item_similarity(matrix)
rmse = compute_rmse_helper(matrix)


def fetch_media(title: str, artist: str) -> dict:
    key = f"{title} {artist}"
    if key in st.session_state.media_cache:
        return st.session_state.media_cache[key]
    info = {"preview_url": None, "artwork_url": None}
    try:
        res = requests.get(
            "https://itunes.apple.com/search",
            params={"term": key, "entity": "song", "limit": 1},
            timeout=6,
        )
        items = res.json().get("results", [])
        if items:
            info["preview_url"] = items[0].get("previewUrl")
            info["artwork_url"] = items[0].get("artworkUrl100")
    except Exception:
        pass
    st.session_state.media_cache[key] = info
    return info


# Top controls
top_a, top_b = st.columns([0.72, 0.28])
with top_a:
    selected_user = st.selectbox("Select Group Member", USERS)
with top_b:
    st.write("")
    if st.button("Refresh from Hugging Face"):
        if CATALOG_PATH.exists():
            CATALOG_PATH.unlink()
        if RATINGS_PATH.exists():
            RATINGS_PATH.unlink()
        st.cache_data.clear()
        st.session_state.extra_ratings = []
        st.rerun()

user_ratings = {}
for track_id in track_ids:
    val = matrix.loc[selected_user, track_id]
    if pd.notna(val):
        user_ratings[track_id] = int(val)

active = st.session_state.active_track
spin_cls = "spinning" if active else ""
now_playing = (
    f"{active['track_name']} — {active['artists']}"
    if active
    else "NO DISC LOADED // CLICK ▶"
)
art_html = (
    f"<img src='{active['artwork_url']}' alt='art' />"
    if active and active.get("artwork_url")
    else ""
)

st.markdown(
    f"""
    <div class="y2k-frame">
        <div class="y2k-bar">
            <span>💿 ماند.EXE</span>
            <span class="y2k-sticker">ITEM-ITEM CF // {selected_user.upper()}</span>
        </div>
        <div class="y2k-deck">
            <div class="cd-disc {spin_cls}">{art_html}</div>
            <div style="flex:1;">
                <div style="font-size:0.76rem;color:#ff9ec4;">★ CD DECK // HUGGING FACE LIVE CATALOG</div>
                <div style="font-size:1.15rem;font-weight:700;">{now_playing}</div>
                <div class="metrics-row">
                    <div class="metric-tag">Item-Item RMSE: <b>{rmse["cf_rmse"]}</b></div>
                    <div class="metric-tag">Popularity RMSE: <b>{rmse["pop_rmse"]}</b></div>
                    <div class="metric-tag">Members: <b>4</b></div>
                    <div class="metric-tag">Tracks: <b>{len(songs_df)}</b></div>
                </div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if active and active.get("preview_url"):
    st.audio(active["preview_url"])

tab1, tab2 = st.tabs(["Player & Recs", "Utility Matrix"])

with tab1:
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.subheader(f"{selected_user}'s Ratings")
        search = st.text_input("Filter tracks by name, artist, or genre", "").strip().lower()

        for _, row in songs_df.iterrows():
            blob = f"{row['track_name']} {row['artists']} {row['track_genre']}".lower()
            if search and search not in blob:
                continue

            tid = row["track_id"]
            current = user_ratings.get(tid, 0)
            c1, c2, c3 = st.columns([0.55, 0.30, 0.15])
            with c1:
                st.markdown(
                    f"**{row['track_name']}**<span class='muted'>{row['artists']} • {row['track_genre']}</span>",
                    unsafe_allow_html=True,
                )
            with c2:
                choice = st.selectbox(
                    "Rating",
                    [0, 1, 2, 3, 4, 5],
                    index=current,
                    key=f"rate_{selected_user}_{tid}",
                    label_visibility="collapsed",
                )
                if choice > 0 and choice != current:
                    st.session_state.extra_ratings.append(
                        {"user": selected_user, "track_id": tid, "rating": float(choice)}
                    )
                    st.rerun()
            with c3:
                if st.button("▶", key=f"play_{tid}"):
                    media = fetch_media(row["track_name"], row["artists"])
                    st.session_state.active_track = {**row.to_dict(), **media}
                    st.rerun()

    with right:
        st.subheader("Recommended For You")
        recs = recommend_for_user(user_ratings, matrix, sim, top_n=8, k=3)
        if not recs:
            st.info("Rate more tracks on the left to generate Item-Item CF matches.")
        for rec in recs:
            song = track_lookup[rec["track_id"]]
            reasons = [
                f"{track_lookup[nid]['track_name']} ({s:.2f})"
                for nid, s, _ in rec["neighbors"]
            ]
            st.markdown(
                f"""
                <div class="rec-box">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <div>
                            <b>{song['track_name']}</b>
                            <div class="muted">{song['artists']} • {song['track_genre']}</div>
                        </div>
                        <div class="rec-stars">{rec['score']:.2f} ★</div>
                    </div>
                    <div class="muted" style="margin-top:6px;">Matched via: {", ".join(reasons)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Load Disc: {song['track_name']}", key=f"load_{song['track_id']}"):
                media = fetch_media(song["track_name"], song["artists"])
                st.session_state.active_track = {**song, **media}
                st.rerun()

with tab2:
    st.subheader("Sparse User–Track Utility Matrix (4 Members)")
    pretty = matrix.copy()
    pretty.columns = [track_lookup[c]["track_name"] for c in pretty.columns]
    st.dataframe(pretty, use_container_width=True)
    st.caption(
        f"Leave-one-out RMSE evaluated on {rmse['n']} pairs: "
        f"Item-Item CF = {rmse['cf_rmse']} vs Popularity = {rmse['pop_rmse']}."
    )
