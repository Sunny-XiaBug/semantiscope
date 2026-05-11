from __future__ import annotations

import math
import re
from typing import List, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from gensim.models import FastText, Word2Vec
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
except Exception:  # pragma: no cover
    nltk = None


APP_TITLE = "SemantiScope"

DEFAULT_CORPUS = """
In the early decades of industrial computing, engineers discovered that meaning could be
approximated through patterns of use. A word rarely travels alone. It appears near verbs,
objects, technical nouns, and descriptive phrases that form a statistical signature. When
researchers collect many documents, these signatures become measurable. Search engines
count terms, normalize frequencies, and compare documents by vectors. Later systems learn
distributed representations in which every word is located in a dense numerical space.

Semantic representation is now a practical layer in modern information systems. A product
analyst can compare customer feedback about performance, battery life, shipping delays, and
service quality. A legal team can map clauses that discuss liability, confidentiality, or
termination. A medical researcher can connect descriptions of symptoms, treatments, and
outcomes across many reports. Although these domains are different, the computational
principle is similar: words that share contexts tend to share meaning.

Traditional models such as TF-IDF are transparent and reliable. They highlight terms that
are important inside a document collection while reducing the impact of common words.
Latent semantic analysis then factorizes the document term matrix and projects words or
documents into a smaller space. This projection can reveal hidden structure, because related
terms often point in similar directions even when the surface vocabulary is noisy.

Neural embedding models add another view. Word2Vec predicts context from a target word or
predicts a target word from context, and the learned parameters become word vectors. CBOW is
usually stable on small corpora, while Skip-Gram can be more sensitive to rare words.
GloVe learns from global co-occurrence statistics and often supports linear analogies such
as king minus man plus woman. FastText extends the idea with character n-grams, so it can
build useful vectors for misspelled or unseen words like computeer by composing subword
signals. Sentence vectors can be approximated by averaging the vectors of words in a
sentence, producing a compact representation for similarity search and clustering.

SemantiScope combines these methods in a single diagnostic workspace. It lets teams inspect
matrix based representations, train local embeddings, compare neural architectures, test
pretrained analogies, and evaluate sentence level similarity. The system is intentionally
interactive: a user can paste a domain corpus, change parameters, and immediately observe
how semantic neighborhoods move. This makes the platform suitable for prototyping text
analytics pipelines, teaching representation learning, and validating the behavior of
embedding models before they are used in production search or recommendation workflows.
""".strip()

STOP_WORDS = "english"
TOKEN_PATTERN = re.compile(r"[a-zA-Z][a-zA-Z']+")


def sentence_split(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if nltk is not None:
        try:
            return [s.strip() for s in nltk.sent_tokenize(cleaned) if s.strip()]
        except LookupError:
            pass
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]


def tokenize(text: str) -> List[str]:
    return [token.lower().strip("'") for token in TOKEN_PATTERN.findall(text)]


def tokenize_documents(documents: Sequence[str]) -> List[List[str]]:
    return [tokens for tokens in (tokenize(doc) for doc in documents) if tokens]


def ensure_training_docs(text: str) -> tuple[List[str], List[List[str]]]:
    documents = sentence_split(text)
    tokens = tokenize_documents(documents)
    return documents, tokens


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return float("nan")
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0:
        return float("nan")
    return float(np.dot(a, b) / denom)


@st.cache_resource(show_spinner=False)
def train_word2vec(
    tokenized_docs: tuple[tuple[str, ...], ...],
    sg: int,
    window: int,
    vector_size: int,
    epochs: int,
) -> Word2Vec:
    return Word2Vec(
        sentences=[list(doc) for doc in tokenized_docs],
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=1,
        sg=sg,
        seed=42,
        epochs=epochs,
    )


@st.cache_resource(show_spinner=False)
def train_fasttext(
    tokenized_docs: tuple[tuple[str, ...], ...],
    window: int,
    vector_size: int,
    epochs: int,
) -> FastText:
    return FastText(
        sentences=[list(doc) for doc in tokenized_docs],
        vector_size=vector_size,
        window=window,
        min_count=1,
        workers=1,
        seed=42,
        epochs=epochs,
        min_n=3,
        max_n=6,
    )


class FallbackGlove:
    """Small deterministic vectors used only when the remote GloVe download is unavailable."""

    def __init__(self) -> None:
        self.vectors = {
            "man": np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
            "woman": np.array([0.0, 1.0, 0.0, 0.0, 0.0]),
            "king": np.array([1.0, 0.0, 1.0, 0.0, 0.0]),
            "queen": np.array([0.0, 1.0, 1.0, 0.0, 0.0]),
            "france": np.array([0.0, 0.0, 0.0, 1.0, 0.0]),
            "paris": np.array([0.0, 0.0, 0.0, 1.0, 1.0]),
            "china": np.array([0.0, 0.0, 0.0, 2.0, 0.0]),
            "beijing": np.array([0.0, 0.0, 0.0, 2.0, 1.0]),
            "japan": np.array([0.0, 0.0, 0.0, 3.0, 0.0]),
            "tokyo": np.array([0.0, 0.0, 0.0, 3.0, 1.0]),
            "computer": np.array([0.5, 0.5, 0.2, 0.0, 0.2]),
            "software": np.array([0.55, 0.45, 0.2, 0.0, 0.3]),
            "hardware": np.array([0.45, 0.55, 0.1, 0.0, 0.25]),
        }

    def __contains__(self, key: str) -> bool:
        return key.lower() in self.vectors

    def __getitem__(self, key: str) -> np.ndarray:
        return self.vectors[key.lower()]

    def similarity(self, a: str, b: str) -> float:
        return cosine(self[a], self[b])

    def most_similar(self, positive: list[str] | None = None, negative: list[str] | None = None, topn: int = 5):
        positive = positive or []
        negative = negative or []
        target = np.zeros(5)
        excluded = {w.lower() for w in positive + negative}
        for word in positive:
            target += self[word]
        for word in negative:
            target -= self[word]
        scores = []
        for word, vector in self.vectors.items():
            if word in excluded:
                continue
            scores.append((word, cosine(target, vector)))
        return sorted(scores, key=lambda item: item[1], reverse=True)[:topn]


@st.cache_resource(show_spinner=False)
def load_glove(use_remote: bool):
    if not use_remote:
        return FallbackGlove(), "fallback"
    try:
        import gensim.downloader as api

        return api.load("glove-twitter-25"), "glove-twitter-25"
    except Exception:
        return FallbackGlove(), "fallback"


def tokenized_cache_key(tokenized_docs: Sequence[Sequence[str]]) -> tuple[tuple[str, ...], ...]:
    return tuple(tuple(doc) for doc in tokenized_docs)


def render_metrics(documents: Sequence[str], tokenized_docs: Sequence[Sequence[str]]) -> None:
    vocab = sorted({word for doc in tokenized_docs for word in doc})
    left, middle, right = st.columns(3)
    left.metric("Documents", len(documents))
    middle.metric("Vocabulary", len(vocab))
    right.metric("Tokens", sum(len(doc) for doc in tokenized_docs))


def module_tfidf_lsa(documents: Sequence[str]) -> None:
    st.subheader("Traditional Statistical Representation")
    st.caption("TF-IDF highlights corpus-specific terms; LSA projects the term space into two latent dimensions.")

    if len(documents) < 2:
        st.warning("Please provide at least two sentences so the document-term matrix is meaningful.")
        return

    vectorizer = TfidfVectorizer(stop_words=STOP_WORDS, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    tfidf = vectorizer.fit_transform(documents)
    terms = vectorizer.get_feature_names_out()

    weights = np.asarray(tfidf.sum(axis=0)).ravel()
    top_indices = weights.argsort()[::-1][:5]
    top_keywords = pd.DataFrame(
        {"keyword": terms[top_indices], "total_tfidf_weight": weights[top_indices].round(4)}
    )

    st.markdown("**Top 5 Keywords**")
    st.dataframe(top_keywords, use_container_width=True, hide_index=True)

    matrix = pd.DataFrame(tfidf.toarray(), columns=terms, index=[f"doc_{idx + 1}" for idx in range(len(documents))])
    st.markdown("**TF-IDF Matrix**")
    st.dataframe(matrix.round(3), use_container_width=True)

    count_vectorizer = CountVectorizer(stop_words=STOP_WORDS, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
    count_matrix = count_vectorizer.fit_transform(documents)
    count_terms = count_vectorizer.get_feature_names_out()

    if len(count_terms) < 2 or count_matrix.shape[0] < 2:
        st.info("The corpus needs more vocabulary and document variation for a 2D LSA projection.")
        return

    n_components = min(2, count_matrix.shape[0] - 1, count_matrix.shape[1] - 1)
    if n_components < 1:
        st.info("The corpus is too small for SVD.")
        return

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    coords = svd.fit_transform(count_matrix.T)
    if coords.shape[1] == 1:
        coords = np.column_stack([coords[:, 0], np.zeros(coords.shape[0])])

    lsa_df = pd.DataFrame({"term": count_terms, "x": coords[:, 0], "y": coords[:, 1]})
    lsa_df["weight"] = np.asarray(count_matrix.sum(axis=0)).ravel()
    fig = px.scatter(
        lsa_df,
        x="x",
        y="y",
        text="term",
        size="weight",
        color="weight",
        color_continuous_scale="Tealrose",
        title="LSA 2D Vocabulary Projection",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(height=560, margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, use_container_width=True)


def module_word2vec(tokenized_docs: Sequence[Sequence[str]]) -> None:
    st.subheader("Word2Vec Training and Architecture Comparison")
    st.caption("Train CBOW or Skip-Gram in real time and inspect nearest neighbors by cosine similarity.")

    if not tokenized_docs:
        st.warning("Please provide a usable English corpus.")
        return

    col_a, col_b, col_c = st.columns([1, 1, 1])
    architecture = col_a.radio("Architecture", ["CBOW", "Skip-Gram"], horizontal=True)
    window = col_b.slider("Context window", 2, 10, 5)
    epochs = col_c.slider("Epochs", 20, 200, 80, step=10)
    vector_size = st.slider("Vector dimension", 20, 150, 80, step=10)

    model = train_word2vec(
        tokenized_cache_key(tokenized_docs),
        sg=1 if architecture == "Skip-Gram" else 0,
        window=window,
        vector_size=vector_size,
        epochs=epochs,
    )

    vocabulary = sorted(model.wv.index_to_key)
    query = st.selectbox("Query word", options=vocabulary, index=vocabulary.index("semantic") if "semantic" in vocabulary else 0)
    topn = min(5, max(1, len(vocabulary) - 1))
    neighbors = model.wv.most_similar(query, topn=topn)
    st.dataframe(
        pd.DataFrame(neighbors, columns=["word", "cosine_similarity"]).assign(
            cosine_similarity=lambda df: df["cosine_similarity"].round(4)
        ),
        use_container_width=True,
        hide_index=True,
    )


def module_glove() -> None:
    st.subheader("Pretrained GloVe Analogy Lab")
    st.caption("Use pretrained vectors for analogies and direct semantic similarity scoring.")

    use_remote = st.toggle(
        "Load online glove-twitter-25 model",
        value=False,
        help="Enable this when network speed allows the gensim downloader model to be cached locally.",
    )
    with st.spinner("Loading pretrained vectors..."):
        model, source = load_glove(use_remote)
    if source == "fallback":
        st.info(
            "Demo mode is using a tiny deterministic analogy vocabulary. Turn on online loading to use gensim's glove-twitter-25 model."
        )
    else:
        st.success("Loaded gensim downloader model: glove-twitter-25")

    left, right = st.columns([2, 1])
    with left:
        st.markdown("**Analogy Calculator: A - B + C**")
        a_col, b_col, c_col = st.columns(3)
        word_a = a_col.text_input("A", "king").strip().lower()
        word_b = b_col.text_input("B", "man").strip().lower()
        word_c = c_col.text_input("C", "woman").strip().lower()

        missing = [word for word in [word_a, word_b, word_c] if word and word not in model]
        if missing:
            st.warning(f"Missing from current vector vocabulary: {', '.join(missing)}")
        else:
            try:
                results = model.most_similar(positive=[word_a, word_c], negative=[word_b], topn=5)
                st.dataframe(
                    pd.DataFrame(results, columns=["result_word", "score"]).assign(score=lambda df: df["score"].round(4)),
                    use_container_width=True,
                    hide_index=True,
                )
            except Exception as exc:
                st.error(f"Analogy failed: {exc}")

    with right:
        st.markdown("**Similarity**")
        word_1 = st.text_input("Word 1", "computer").strip().lower()
        word_2 = st.text_input("Word 2", "software").strip().lower()
        if word_1 and word_2:
            if word_1 not in model or word_2 not in model:
                st.warning("One or both words are missing from the active vocabulary.")
            else:
                try:
                    st.metric("Cosine similarity", f"{model.similarity(word_1, word_2):.4f}")
                except Exception as exc:
                    st.error(f"Similarity failed: {exc}")

    examples = pd.DataFrame(
        [
            ("king", "man", "woman", "queen"),
            ("paris", "france", "china", "beijing"),
            ("tokyo", "japan", "france", "paris"),
        ],
        columns=["A", "B", "C", "expected_neighborhood"],
    )
    st.markdown("**Suggested Analogy Probes**")
    st.dataframe(examples, use_container_width=True, hide_index=True)


def sentence_vector(sentence: str, model: FastText) -> np.ndarray:
    vectors = []
    for word in tokenize(sentence):
        try:
            vectors.append(model.wv[word])
        except KeyError:
            continue
    if not vectors:
        return np.array([])
    return np.mean(vectors, axis=0)


def module_fasttext_sent2vec(tokenized_docs: Sequence[Sequence[str]]) -> None:
    st.subheader("FastText OOV Handling and Sentence Vectors")
    st.caption("FastText uses subword n-grams for unseen terms; sentence vectors are simulated by average pooling.")

    if not tokenized_docs:
        st.warning("Please provide a usable English corpus.")
        return

    col_a, col_b = st.columns(2)
    window = col_a.slider("FastText context window", 2, 10, 5)
    epochs = col_b.slider("FastText epochs", 20, 200, 80, step=10)
    vector_size = st.slider("FastText vector dimension", 20, 150, 80, step=10)

    cache_key = tokenized_cache_key(tokenized_docs)
    w2v = train_word2vec(cache_key, sg=0, window=window, vector_size=vector_size, epochs=epochs)
    ft = train_fasttext(cache_key, window=window, vector_size=vector_size, epochs=epochs)

    oov_word = st.text_input("OOV or misspelled word", "computeer").strip().lower()
    oov_left, oov_right = st.columns(2)
    with oov_left:
        st.markdown("**Word2Vec lookup**")
        try:
            _ = w2v.wv[oov_word]
            st.success("Word2Vec found an in-vocabulary vector.")
        except KeyError:
            st.error("Out-of-vocabulary: Word2Vec cannot infer this word.")
    with oov_right:
        st.markdown("**FastText nearest words**")
        try:
            ft_results = ft.wv.most_similar(oov_word, topn=min(5, len(ft.wv.index_to_key)))
            st.dataframe(
                pd.DataFrame(ft_results, columns=["word", "score"]).assign(score=lambda df: df["score"].round(4)),
                use_container_width=True,
                hide_index=True,
            )
        except Exception as exc:
            st.error(f"FastText inference failed: {exc}")

    st.markdown("**Sent2Vec-style Average Pooling**")
    sent_a = st.text_area(
        "Sentence A",
        "Semantic representation systems compare customer feedback about battery life and service quality.",
        height=90,
    )
    sent_b = st.text_area(
        "Sentence B",
        "Embedding models help analysts measure whether product reviews discuss similar ideas.",
        height=90,
    )
    vec_a = sentence_vector(sent_a, ft)
    vec_b = sentence_vector(sent_b, ft)
    score = cosine(vec_a, vec_b)
    if math.isnan(score):
        st.warning("At least one sentence did not produce a valid vector.")
    else:
        st.metric("Sentence vector cosine similarity", f"{score:.4f}")


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide", page_icon="S")
    st.title("SemantiScope: Semantic Representation and Contrastive Analysis System")
    st.caption("An interactive workspace for TF-IDF, LSA, Word2Vec, GloVe, FastText, and sentence-level similarity.")

    with st.sidebar:
        st.header("Corpus Control")
        corpus = st.text_area("English training corpus", DEFAULT_CORPUS, height=360)
        st.caption("Paste a 500-1000 word domain corpus to retrain all local models instantly.")

    documents, tokenized_docs = ensure_training_docs(corpus)
    render_metrics(documents, tokenized_docs)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "TF-IDF and LSA",
            "Word2Vec",
            "GloVe Analogies",
            "FastText and Sent2Vec",
        ]
    )
    with tab1:
        module_tfidf_lsa(documents)
    with tab2:
        module_word2vec(tokenized_docs)
    with tab3:
        module_glove()
    with tab4:
        module_fasttext_sent2vec(tokenized_docs)


if __name__ == "__main__":
    main()
