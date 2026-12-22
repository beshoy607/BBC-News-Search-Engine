# BBC News Search Engine

A search engine for about 42,000 BBC News articles with three ways to search, built for a data mining and information retrieval course.

## Search modes

| Mode | How it finds articles |
|---|---|
| **TF-IDF** | Scores articles with an inverted index written from scratch |
| **Word2Vec** | Adds related words to the query, then scores with TF-IDF. The model is trained on the articles themselves. |
| **BERT** | Compares the meaning of the query with each article using `all-MiniLM-L6-v2` embeddings and cosine similarity |

The web app also filters by year, sorts results, highlights matching words, keeps recent searches, and has voice input and a dark mode.

## Run it

**1. Install**

```bash
git clone https://github.com/beshoy607/BBC-News-Search-Engine.git
cd BBC-News-Search-Engine
pip install -r requirements.txt
```

**2. Get the articles.** They belong to the BBC, so they are not included here. Download the [BBC News dataset from Kaggle](https://www.kaggle.com/datasets/gpreda/bbc-news) and save the CSV in this folder as `bbc_news.csv`. The dataset is updated regularly, so your copy may have more articles than ours.

**3. Start the app**

```bash
python app.py
```

Then open http://127.0.0.1:5000. The first start is slow, because it downloads the BERT model and creates an embedding for every article. The embeddings are saved to `bert_embeddings.pkl`; delete that file if you change the dataset.

**Images are optional.** The last cell of the notebook collects article images and creates `bbc_image_data.csv` and `bbc_images/`. Without them, results have no pictures.

## Files

| File | Contents |
|---|---|
| `app.py` | The search code and the Flask web app |
| `templates/`, `static/` | The web page |
| `IR_Project_with_Image_Retrieval.ipynb` | The project step by step, including relevance feedback, evaluation and image collection |

## Known limitations

- Article categories come from simple keyword rules, so some are wrong.
- There are no human relevance judgements for this dataset, so search quality has not been properly measured.

## Team

Beshoy Nader and Mariam Sharafeldin, Zewail City
