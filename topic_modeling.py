# Import shared modules
from nlp_helpers.common_imports import *

# Import additional libraries
# from __future__ import annotations
from bertopic import BERTopic

# Import shared modules
from nlp_helpers.common_imports import *

class TopicModelReview:
    """
    BERTopic wrapper for hotel (or generic) reviews.
    - Fits on a text column in a pandas DataFrame.
    - Exposes tidy tables (topic_info, top words) and Plotly figures (barchart, heatmap).
    """

    def __init__(
        self,
        text_col: str,
        embedding_model: str = "all-MiniLM-L6-v2",
        calculate_probabilities: bool = True,
        verbose: bool = True,
        topic_model: Optional[BERTopic] = None,
    ):
        """
        text_col: column in df containing the review text (cleaned string).
        embedding_model: Sentence-Transformers model id or embedding callable.
        topic_model: pass a preconfigured BERTopic instance if you want custom UMAP/HDBSCAN.
        """
        self.text_col = text_col
        self.model = topic_model or BERTopic(
            embedding_model=embedding_model,
            calculate_probabilities=calculate_probabilities,
            verbose=verbose,
        )
        self._fitted = False
        self._topics: Optional[List[int]] = None
        self._probs = None
        self._labels_map: Dict[int, str] = {}

    # ----------------------------- Fit & Transform -----------------------------

    def fit(self, df: pd.DataFrame, dropna: bool = True, min_len: int = 3) -> "TopicModelReview":
        """
        Fit BERTopic on df[text_col]. Returns self.
        - dropna: drop rows where text is null/empty.
        - min_len: discard very short texts.
        """
        texts = df[self.text_col].astype(str)
        if dropna:
            mask = texts.str.len().ge(min_len)
            texts = texts[mask]
        docs = texts.tolist()

        topics, probs = self.model.fit_transform(docs)
        self._topics, self._probs = topics, probs
        self._fitted = True

        print()
        self.topics_summary()

        return self

    def transform(self, df: pd.DataFrame, dropna: bool = True, min_len: int = 3) -> Tuple[List[int], Iterable]:
        """Assign topics to new data (requires prior fit)."""
        self._ensure_fitted()
        texts = df[self.text_col].astype(str)
        if dropna:
            mask = texts.str.len().ge(min_len)
            texts = texts[mask]
        return self.model.transform(texts.tolist())

    # ----------------------------- Tables / Data -------------------------------

    def topic_info(self, exclude_outliers: bool = True) -> pd.DataFrame:
        """
        Returns BERTopic's topic summary: columns ['Topic','Count','Name'] (plus extras).
        """
        self._ensure_fitted()
        info = self.model.get_topic_info()
        if exclude_outliers:
            info = info[info["Topic"] != -1]
        return info.reset_index(drop=True)

    def top_words_table(
			self,
			n_topics: int = 3,
			topn: int = 10,
			verbose: bool = True,
		) -> pd.DataFrame:
        """
		Return a tidy table of the top `topn` words for the `n_topics`
		most frequent (non -1) topics.

		Columns: ['Topic','Name','Count','Rank','Term','Weight'].

        If verbose=True, also prints a readable summary like:

    		Topic Topic 1 (Count=123)
    		Top words:
    			• location        0.134
    			• city            0.097
    			• center          0.082
    			• metro           0.064
    			• walking         0.058
        """
        self._ensure_fitted()
        info = self.topic_info(exclude_outliers=True).head(n_topics)
        rows = []

        for _, r in info.iterrows():
            tid = int(r["Topic"])
            words = self.model.get_topic(tid) or []

            for rank, (term, wt) in enumerate(words[:topn], start=1):
                rows.append({
	                "Topic": tid,
	                "Name": r["Name"],
	                "Count": int(r["Count"]),
	                "Rank": rank,
	                "Term": term,
	                "Weight": float(wt),
                })

            if verbose:
                print(f"\nTopic {r['Name']} (Count={r['Count']})")
                print("Top words:")
                for term, wt in words[:topn]:
                	print(f"   • {term:<15} {wt:.3f}")

        if verbose:
        	print(f"\nListed top {topn} words for {len(info)} topics\n")

        return pd.DataFrame(rows)

    def topics_summary(self) -> str:
        """Human-readable summary line: #docs, #topics (excl. -1)."""
        self._ensure_fitted()
        topics = [t for t in (self._topics or []) if t != -1]
        n_docs = len(self._topics or [])
        n_topics = len(set(topics))
        return f"Model fitted on {n_docs} docs; discovered_topics={n_topics} (+ outliers if any)"

    # ----------------------------- Labels / Naming -----------------------------

    def set_topic_labels(self, labels_map: Optional[Dict[int, str]] = None, include_outliers: bool = True) -> None:
        """
        Set custom labels for topics.
        - If labels_map is None, uses model.get_topic_info() 'Name' as labels.
        """
        self._ensure_fitted()
        if labels_map is None:
            info = self.model.get_topic_info()
            labels_map = {int(r.Topic): str(r.Name) for _, r in info.iterrows() if int(r.Topic) != -1}
        if include_outliers:
            labels_map[-1] = labels_map.get(-1, "Topic -1 — Outliers")
        self._labels_map = labels_map
        self.model.set_topic_labels(labels_map)

    # ----------------------------- Figures (Plotly) ----------------------------

    def fig_barchart(
        self,
        title: str = "Topic Word Scores",
        top_n_topics: int = 8,
        n_words: int = 5,
        width: int = 280,
        height: int = 300,
        custom_labels: bool = True,
    ):
        """
        Interactive bar chart of topics and top-n words (Plotly Figure).
        Save to HTML with fig.write_html("file.html").
        """
        self._ensure_fitted()
        fig = self.model.visualize_barchart(
            title=title,
            top_n_topics=top_n_topics,
            n_words=n_words,
            custom_labels=custom_labels,
            width=width,
            height=height,
        )
        return fig

    def fig_heatmap(
        self,
        top_n_topics: int = 10,
        width: int = 280,
        height: int = 300,
    ):
        """Similarity matrix heatmap (Plotly Figure)."""
        self._ensure_fitted()
        return self.model.visualize_heatmap(top_n_topics=top_n_topics, width=width, height=height)

    # ----------------------------- Utilities -----------------------------------

    def get_document_topics(self) -> pd.DataFrame:
        """
        Return a DataFrame mapping document index -> assigned topic (and probability if available).
        """
        self._ensure_fitted()
        df = pd.DataFrame({"topic": self._topics})
        if self._probs is not None:
            # max probability per document (if calculate_probabilities=True)
            import numpy as np
            maxp = [float(np.max(p)) if p is not None else None for p in self._probs]
            df["topic_prob"] = maxp
        return df

    def _ensure_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Topic model is not fitted yet. Call .fit(df) first.")
