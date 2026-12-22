import html
import re
import time
import math
import string
import os
import pickle
from collections import defaultdict

import pandas as pd
from flask import Flask, render_template, request, send_from_directory
from gensim.models import Word2Vec

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

app = Flask(__name__)

recent_searches = []

if not os.path.exists("bbc_news.csv"):
    raise SystemExit("bbc_news.csv is missing. The README explains where to download it.")

df = pd.read_csv("bbc_news.csv", on_bad_lines="skip")
df = df.dropna(subset=["description"])
df = df.reset_index(drop=True)

df["pubDate"] = pd.to_datetime(df["pubDate"], errors="coerce")
df["year"] = df["pubDate"].dt.year

min_year = int(df["year"].min())
max_year = int(df["year"].max())

# Images are optional: without them, results simply have no picture.
if os.path.exists("bbc_image_data.csv"):
    image_df = pd.read_csv("bbc_image_data.csv")
else:
    image_df = pd.DataFrame(columns=["doc_id", "title", "description", "image_path"])
image_df["doc_id"] = image_df["doc_id"].astype(int)
image_df["title"] = image_df["title"].fillna("").astype(str)
image_df["description"] = image_df["description"].fillna("").astype(str)

documents = df["description"].tolist()


def fix_image_path(path):
    path = str(path).replace("\\", "/")
    return "/" + path if path.startswith("bbc_images") else "/bbc_images/" + path


bad_words = {
    "say", "said", "make", "also", "one", "new", "get", "year", "three", "last",
    "been", "over", "after", "before", "their", "they", "them", "his", "her", "its"
}


def get_image_for_doc(doc_id, query_words=None):
    img_row = image_df[image_df["doc_id"] == doc_id]

    if not img_row.empty:
        return fix_image_path(img_row.iloc[0]["image_path"])

    if query_words:
        important_words = []

        for word in query_words:
            if word not in bad_words and len(word) > 2 and word.isalpha():
                important_words.append(word)

        combined_text = (
            image_df["title"].str.lower() + " " +
            image_df["description"].str.lower()
        )

        if len(important_words) >= 2:
            mask = pd.Series(True, index=image_df.index)

            for word in important_words[:2]:
                mask = mask & combined_text.str.contains(word, na=False, regex=False)

            matched = image_df[mask]

            if not matched.empty:
                return fix_image_path(matched.iloc[0]["image_path"])

        for word in important_words:
            if word == "donald" and "trump" in important_words:
                continue

            matched = image_df[
                image_df["title"].str.lower().str.contains(word, na=False, regex=False) |
                image_df["description"].str.lower().str.contains(word, na=False, regex=False)
            ]

            if not matched.empty:
                return fix_image_path(matched.iloc[0]["image_path"])

    return None


def preprocess(text):
    text = str(text).lower()
    words = re.findall(r"\b[a-z]+\b", text)

    stop_words = {
        "the", "is", "in", "and", "to", "of", "a", "an", "on", "for", "with",
        "as", "by", "at", "from", "this", "that", "it", "be", "are", "was",
        "were", "has", "have", "had", "will", "would", "can", "could", "about"
    }

    clean = []

    for w in words:
        if w not in stop_words and w not in string.punctuation:
            if w.endswith("ing") and len(w) > 5:
                w = w[:-3]
            elif w.endswith("ed") and len(w) > 4:
                w = w[:-2]
            elif w.endswith("s") and len(w) > 3:
                w = w[:-1]

            clean.append(w)

    return clean


processed_docs = [preprocess(doc) for doc in documents]

inverted_index = defaultdict(dict)

for doc_id, tokens in enumerate(processed_docs):
    for word in tokens:
        inverted_index[word][doc_id] = inverted_index[word].get(doc_id, 0) + 1


word2vec_model = Word2Vec(
    sentences=processed_docs,
    vector_size=100,
    window=5,
    min_count=2,
    workers=4,
    sg=1
)


print("Loading BERT model...")

bert_model = SentenceTransformer("all-MiniLM-L6-v2")

embedding_file = "bert_embeddings.pkl"

if os.path.exists(embedding_file):
    print("Loading saved BERT embeddings...")

    with open(embedding_file, "rb") as f:
        bert_embeddings = pickle.load(f)

else:
    print("Creating BERT embeddings...")

    bert_embeddings = bert_model.encode(
        documents,
        show_progress_bar=True
    )

    with open(embedding_file, "wb") as f:
        pickle.dump(bert_embeddings, f)

    print("BERT embeddings saved")

print("BERT embeddings ready")


def get_embedding_words(word, k=3):
    if word not in word2vec_model.wv:
        return []

    related = word2vec_model.wv.most_similar(word, topn=10)

    result = []

    for w, score in related:
        if w not in bad_words and len(w) > 2 and w.isalpha():
            result.append(w)

        if len(result) == k:
            break

    print("Word2Vec for", word, "->", result)

    return result


def get_category(title, description):
    text = (str(title) + " " + str(description)).lower()

    if any(w in text for w in ["trump", "biden", "election", "president", "minister", "government"]):
        return "Politics"

    if any(w in text for w in ["football", "sport", "match", "team", "coach", "player"]):
        return "Sports"

    if any(w in text for w in ["business", "oil", "market", "price", "economy", "bank"]):
        return "Business"

    if any(w in text for w in ["ai", "technology", "tech", "computer", "app", "online"]):
        return "Technology"

    if any(w in text for w in ["war", "ukraine", "russia", "israel", "gaza"]):
        return "World"

    return "News"


def highlight_text(text, query_words):
    highlighted = html.escape(str(text))

    for word in query_words:
        if len(word) > 2 and word.isalpha():
            pattern = re.compile(rf"({re.escape(word)})", re.IGNORECASE)
            highlighted = pattern.sub(r"<mark>\1</mark>", highlighted)

    return highlighted


def tf_idf_search(query, top_n=5, image_words=None):
    q = preprocess(query)

    scores = {}
    N = len(processed_docs)

    for word in q:
        if word in inverted_index:
            df_word = len(inverted_index[word])
            idf = math.log(N / df_word)

            for doc_id, tf in inverted_index[word].items():
                scores[doc_id] = scores.get(doc_id, 0) + tf * idf

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    output = []
    seen_links = set()

    for doc_id, score in ranked:
        link = df.loc[doc_id, "link"]

        if link in seen_links:
            continue

        title = df.loc[doc_id, "title"]
        description = df.loc[doc_id, "description"]

        output.append({
            "doc_id": doc_id,
            "score": round(score, 3),
            "title": title,
            "description": description,
            "link": link,
            "image": get_image_for_doc(doc_id, image_words),
            "category": get_category(title, description),
            "year": int(df.loc[doc_id, "year"]) if pd.notna(df.loc[doc_id, "year"]) else None
        })

        seen_links.add(link)

        if len(output) == top_n:
            break

    return pd.DataFrame(output)


def bert_search(query, top_n=5):
    query_embedding = bert_model.encode([query])

    similarities = cosine_similarity(
        query_embedding,
        bert_embeddings
    )[0]

    ranked = np.argsort(similarities)[::-1]

    output = []
    seen_links = set()

    for doc_id in ranked:
        link = df.loc[doc_id, "link"]

        if link in seen_links:
            continue

        title = df.loc[doc_id, "title"]
        description = df.loc[doc_id, "description"]

        score = float(similarities[doc_id])

        output.append({
            "doc_id": doc_id,
            "score": round(score, 3),
            "title": title,
            "description": description,
            "link": link,
            "image": get_image_for_doc(doc_id, preprocess(query)),
            "category": get_category(title, description),
            "year": int(df.loc[doc_id, "year"]) if pd.notna(df.loc[doc_id, "year"]) else None
        })

        seen_links.add(link)

        if len(output) == top_n:
            break

    return pd.DataFrame(output)


def expand_query(query):
    tokens = preprocess(query)
    new_q = tokens.copy()

    for w in tokens:
        related = get_embedding_words(w, k=3)

        for r in related:
            if r not in new_q:
                new_q.append(r)

    return new_q


def filter_by_year(df_results, from_year=None, to_year=None):
    if df_results.empty:
        return df_results

    if not from_year or not to_year:
        return df_results

    from_year = int(from_year)
    to_year = int(to_year)

    filtered_rows = []

    for _, row in df_results.iterrows():
        doc_year = row.get("year")

        if doc_year is not None:
            if from_year <= int(doc_year) <= to_year:
                filtered_rows.append(row)

    return pd.DataFrame(filtered_rows)


def add_match_percentage(results):
    if not results:
        return results

    max_score = max(r["score"] for r in results)

    for r in results:
        if max_score > 0:
            r["match"] = round((r["score"] / max_score) * 100)
        else:
            r["match"] = 0

    return results


def search(
    query,
    mode="semantic",
    top_n=5,
    sort_by="desc",
    from_year=None,
    to_year=None
):
    candidate_count = max(top_n * 20, 100)

    if mode == "semantic":
        expanded = expand_query(query)

        df_results = tf_idf_search(
            " ".join(expanded),
            top_n=candidate_count,
            image_words=expanded
        )

    elif mode == "bert":
        expanded = preprocess(query)

        df_results = bert_search(
            query,
            top_n=candidate_count
        )

    else:
        expanded = preprocess(query)

        df_results = tf_idf_search(
            query,
            top_n=candidate_count,
            image_words=expanded
        )

    df_results = filter_by_year(
        df_results,
        from_year=from_year,
        to_year=to_year
    )

    if not df_results.empty:
        if sort_by == "asc":
            df_results = df_results.sort_values(by="score", ascending=True)
        else:
            df_results = df_results.sort_values(by="score", ascending=False)

        df_results = df_results.head(top_n)

    return df_results, expanded


@app.route("/", methods=["GET", "POST"])
def home():
    results = []
    query = ""
    expanded = []
    search_time = None
    avg_score = 0
    top_category = "None"

    selected_from_year = min_year
    selected_to_year = max_year

    if request.method == "POST":
        query = request.form["query"]

        if query not in recent_searches:
            recent_searches.insert(0, query)

        if len(recent_searches) > 5:
            recent_searches.pop()

        mode = request.form.get("search_mode", "semantic")
        top_n = int(request.form.get("top_n", 5))
        sort_by = request.form.get("sort_by", "desc")

        selected_from_year = int(request.form.get("from_year", min_year))
        selected_to_year = int(request.form.get("to_year", max_year))

        start = time.time()

        df_results, expanded = search(
            query,
            mode=mode,
            top_n=top_n,
            sort_by=sort_by,
            from_year=selected_from_year,
            to_year=selected_to_year
        )

        end = time.time()

        search_time = round(end - start, 3)

        if not df_results.empty:
            results = df_results.to_dict("records")
            results = add_match_percentage(results)

            query_words = preprocess(query)

            for r in results:
                r["description"] = highlight_text(r["description"], query_words)
                r["title"] = highlight_text(r["title"], query_words)

            avg_score = round(
                sum(r["score"] for r in results) / len(results),
                3
            )

            top_category = results[0]["category"]

    return render_template(
        "index.html",
        results=results,
        query=query,
        expanded_query=expanded,
        search_time=search_time,
        recent_searches=recent_searches,
        avg_score=avg_score,
        top_category=top_category,
        min_year=min_year,
        max_year=max_year,
        selected_from_year=selected_from_year,
        selected_to_year=selected_to_year
    )


@app.route("/bbc_images/<path:filename>")
def serve_image(filename):
    return send_from_directory("bbc_images", filename)


if __name__ == "__main__":
    app.run()