

import os
import re
import json
import time
import hashlib
import warnings
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
import networkx as nx

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------------------
# 0. CONFIGURATION
# --------------------------------------------------------------------------------------------------

DBLP_PATH = r"data/dblp.csv"
ARXIV_PATH = r"data/arxiv.csv"
OUTPUT_DIR = r"output"

MAX_DBLP_ROWS = None
MAX_ARXIV_ROWS = None

# Similarity and retrieval parameters
TITLE_NGRAM_THRESHOLD = 0.88
SEMANTIC_DUPLICATE_THRESHOLD = 0.96
TOP_K_RETRIEVAL = 10
MAX_GAP_CANDIDATES = 100
MAX_PAPERS_FOR_PAIRWISE_GAPS = 10000
N_TOPIC_CLUSTERS = 20
RANDOM_STATE = 42

# Optional LLM configuration
USE_LLM = True
OPENAI_MODEL = "gpt-4.1-mini"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()

# MCDA weights: must sum to 1.0
MCDA_WEIGHTS = {
    "novelty": 0.25,
    "significance": 0.20,
    "evidence": 0.25,
    "feasibility": 0.20,
    "uncertainty": 0.10,
}

# Embedding configuration
USE_SENTENCE_TRANSFORMERS = True
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(OUTPUT_DIR, exist_ok=True)
OUT = Path(OUTPUT_DIR)


# --------------------------------------------------------------------------------------------------
# COMMON UTILITIES
# --------------------------------------------------------------------------------------------------

def log(message):
    print(f"\n[{time.strftime('%H:%M:%S')}] {message}")


def save_json(data, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def safe_str(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    return str(value).strip()


def first_existing_column(df, candidates):
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def read_dataset(path, max_rows=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Update DBLP_PATH / ARXIV_PATH in the configuration section."
        )

    suffix = path.suffix.lower()
    log(f"Loading {path}")

    if suffix == ".csv":
        df = pd.read_csv(path, nrows=max_rows, low_memory=False)
    elif suffix in [".json", ".jsonl"]:
        try:
            df = pd.read_json(path, lines=(suffix == ".jsonl"))
        except ValueError:
            df = pd.read_json(path)
        if max_rows is not None:
            df = df.head(max_rows)
    elif suffix == ".parquet":
        df = pd.read_parquet(path)
        if max_rows is not None:
            df = df.head(max_rows)
    else:
        raise ValueError(f"Unsupported file format: {suffix}. Use CSV, JSON, JSONL or Parquet.")

    if df.empty:
        raise ValueError(f"No records found in {path}")

    log(f"Loaded {len(df):,} records; columns: {list(df.columns)}")
    return df


def normalize_title(value):
    value = safe_str(value).lower()
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def normalize_doi(value):
    value = safe_str(value).lower()
    value = value.replace("https://doi.org/", "").replace("http://doi.org/", "")
    value = value.replace("doi:", "").strip()
    return value.rstrip(" .;,/")


def normalize_authors(value):
    if isinstance(value, list):
        items = value
    else:
        raw = safe_str(value)
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
            items = parsed if isinstance(parsed, list) else [raw]
        except Exception:
            items = re.split(r";|\||\band\b", raw)

    cleaned = []
    for item in items:
        if isinstance(item, dict):
            name = item.get("name") or item.get("author") or item.get("full_name") or ""
        else:
            name = item
        name = re.sub(r"\s+", " ", safe_str(name)).strip(" ,;")
        if name:
            cleaned.append(name)
    return list(dict.fromkeys(cleaned))


def parse_year(value):
    text = safe_str(value)
    match = re.search(r"(19|20)\d{2}", text)
    return int(match.group(0)) if match else np.nan


def parse_list(value):
    if isinstance(value, list):
        return [safe_str(x) for x in value if safe_str(x)]
    text = safe_str(value)
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [safe_str(x) for x in parsed if safe_str(x)]
    except Exception:
        pass
    return [x.strip() for x in re.split(r";|\||,", text) if x.strip()]


def stable_id(prefix, value):
    digest = hashlib.sha1(safe_str(value).encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def optional_openai_client():
    if not USE_LLM or not OPENAI_API_KEY:
        return None
    try:
        from openai import OpenAI
        return OpenAI(api_key=OPENAI_API_KEY)
    except Exception as exc:
        log(f"OpenAI client unavailable; using fallback methods. Reason: {exc}")
        return None


LLM_CLIENT = optional_openai_client()


def llm_json(prompt, fallback):
    """Request JSON from an LLM; use a clearly marked fallback if unavailable or unsuccessful."""
    if LLM_CLIENT is None:
        return fallback, "RULE_BASED_FALLBACK"

    try:
        response = LLM_CLIENT.chat.completions.create(
            model=OPENAI_MODEL,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a cautious scientific literature analysis assistant. "
                        "Use only the supplied source text. Do not invent citations, findings, "
                        "datasets, methods, or limitations. If information is absent, write "
                        "'Not Reported'. Return valid JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content
        return json.loads(content), "LLM"
    except Exception as exc:
        log(f"LLM request failed; using fallback. Reason: {exc}")
        return fallback, "RULE_BASED_FALLBACK"


# --------------------------------------------------------------------------------------------------
# STAGE 1 — MULTI-SOURCE LITERATURE ACQUISITION AND INTEGRATION
# --------------------------------------------------------------------------------------------------

def standardize_dataset(df, source_name):
    df = df.copy()

    title_col = first_existing_column(
        df, ["title", "paper_title", "name", "publication_title"]
    )
    if title_col is None:
        raise ValueError(f"{source_name}: Could not identify title column. Columns: {list(df.columns)}")

    abstract_col = first_existing_column(
        df, ["abstract", "summary", "description", "paper_abstract"]
    )
    author_col = first_existing_column(
        df, ["authors", "author", "author_names", "creator"]
    )
    year_col = first_existing_column(
        df, ["year", "publication_year", "published", "date", "publication_date", "created"]
    )
    doi_col = first_existing_column(df, ["doi", "DOI", "digital_object_identifier"])
    id_col = first_existing_column(
        df, ["id", "paper_id", "key", "arxiv_id", "paperId", "record_id"]
    )
    category_col = first_existing_column(
        df, ["categories", "category", " 분야", "subject", "subjects", "primary_category"]
    )
    citation_col = first_existing_column(
        df, ["citation_count", "citations", "cited_by_count", "n_citation"]
    )
    references_col = first_existing_column(
        df, ["references", "reference_ids", "refs", "reference"]
    )
    url_col = first_existing_column(df, ["url", "link", "pdf_url"])

    out = pd.DataFrame()
    out["source"] = source_name
    out["original_id"] = df[id_col].astype(str) if id_col else [
        f"{source_name}_{i}" for i in range(len(df))
    ]
    out["title"] = df[title_col].map(safe_str)
    out["abstract"] = df[abstract_col].map(safe_str) if abstract_col else ""
    out["authors"] = df[author_col].apply(normalize_authors) if author_col else [[] for _ in range(len(df))]
    out["year"] = df[year_col].apply(parse_year) if year_col else np.nan
    out["doi"] = df[doi_col].apply(normalize_doi) if doi_col else ""
    out["categories"] = df[category_col].apply(parse_list) if category_col else [[] for _ in range(len(df))]
    out["citation_count"] = pd.to_numeric(df[citation_col], errors="coerce").fillna(0) if citation_col else 0
    out["references"] = df[references_col].apply(parse_list) if references_col else [[] for _ in range(len(df))]
    out["url"] = df[url_col].map(safe_str) if url_col else ""

    out["title_norm"] = out["title"].apply(normalize_title)
    out["authors_norm"] = out["authors"].apply(
        lambda x: sorted(set(normalize_title(a) for a in x if normalize_title(a)))
    )
    out["paper_uid"] = [
        stable_id(source_name, f"{source_name}|{oid}|{title}")
        for oid, title in zip(out["original_id"], out["title"])
    ]

    out = out[out["title_norm"].str.len() > 0].copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out["citation_count"] = pd.to_numeric(out["citation_count"], errors="coerce").fillna(0)
    return out.reset_index(drop=True)


def stage1_integrate():
    log("STAGE 1: Loading and standardizing DBLP and arXiv datasets")

    dblp_raw = read_dataset(DBLP_PATH, MAX_DBLP_ROWS)
    arxiv_raw = read_dataset(ARXIV_PATH, MAX_ARXIV_ROWS)

    dblp = standardize_dataset(dblp_raw, "DBLP")
    arxiv = standardize_dataset(arxiv_raw, "ARXIV")

    all_papers = pd.concat([dblp, arxiv], ignore_index=True)
    all_papers["match_status"] = "UNMATCHED"
    all_papers["match_confidence"] = 0.0
    all_papers["canonical_paper_uid"] = all_papers["paper_uid"]

    duplicate_rows = []

    # DOI-based exact matching
    doi_groups = all_papers[all_papers["doi"] != ""].groupby("doi").groups
    for doi, indices in doi_groups.items():
        indices = list(indices)
        if len(indices) > 1:
            canonical = all_papers.loc[indices[0], "paper_uid"]
            for idx in indices[1:]:
                all_papers.loc[idx, "match_status"] = "DOI_MATCH"
                all_papers.loc[idx, "match_confidence"] = 1.0
                all_papers.loc[idx, "canonical_paper_uid"] = canonical
                duplicate_rows.append({
                    "paper_uid_1": canonical,
                    "paper_uid_2": all_papers.loc[idx, "paper_uid"],
                    "match_method": "DOI",
                    "similarity": 1.0,
                    "decision": "AUTO_MERGE",
                })

    # Character n-gram title retrieval and author-year verification
    # TF-IDF is used to retrieve candidate pairs; only high-confidence candidates are auto-merged.
    remaining = all_papers[all_papers["match_status"] == "UNMATCHED"].copy()
    if len(remaining) >= 2:
        try:
            vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1)
            title_matrix = vectorizer.fit_transform(remaining["title_norm"].tolist())
            sim = cosine_similarity(title_matrix, dense_output=False).tocoo()

            seen = set()
            for i, j, score in zip(sim.row, sim.col, sim.data):
                if i >= j or score < TITLE_NGRAM_THRESHOLD:
                    continue
                pair = (min(i, j), max(i, j))
                if pair in seen:
                    continue
                seen.add(pair)

                a = remaining.iloc[i]
                b = remaining.iloc[j]
                same_year = (
                    pd.notna(a["year"]) and pd.notna(b["year"]) and int(a["year"]) == int(b["year"])
                )
                authors_a = set(a["authors_norm"])
                authors_b = set(b["authors_norm"])
                author_overlap = (
                    len(authors_a & authors_b) / max(1, len(authors_a | authors_b))
                    if authors_a and authors_b else 0.0
                )

                verified = same_year and (author_overlap >= 0.30 or not authors_a or not authors_b)
                confidence = float(score) * (0.85 + 0.15 * author_overlap) if verified else float(score)

                duplicate_rows.append({
                    "paper_uid_1": a["paper_uid"],
                    "paper_uid_2": b["paper_uid"],
                    "match_method": "CHAR_NGRAM_TITLE_AUTHOR_YEAR",
                    "similarity": round(float(score), 4),
                    "author_overlap": round(author_overlap, 4),
                    "same_year": same_year,
                    "decision": "AUTO_MERGE" if verified and score >= 0.94 else "REVIEW_REQUIRED",
                })

                if verified and score >= 0.94:
                    idx_b = all_papers.index[all_papers["paper_uid"] == b["paper_uid"]]
                    if len(idx_b):
                        all_papers.loc[idx_b[0], "match_status"] = "TITLE_AUTHOR_YEAR_MATCH"
                        all_papers.loc[idx_b[0], "match_confidence"] = confidence
                        all_papers.loc[idx_b[0], "canonical_paper_uid"] = a["canonical_paper_uid"]

        except Exception as exc:
            log(f"Duplicate candidate retrieval skipped: {exc}")

    # Consolidate only records assigned to the same canonical identifier.
    # Preserve source IDs and provenance in the integrated record.
    integrated_rows = []
    for canonical_id, group in all_papers.groupby("canonical_paper_uid", sort=False):
        first = group.iloc[0].copy()

        # Prefer non-empty metadata from any record in the group.
        for col in ["abstract", "doi", "url"]:
            if not safe_str(first[col]):
                vals = [safe_str(x) for x in group[col] if safe_str(x)]
                if vals:
                    first[col] = vals[0]

        author_union = []
        for author_list in group["authors"]:
            author_union.extend(author_list)
        first["authors"] = list(dict.fromkeys(author_union))

        category_union = []
        for cat_list in group["categories"]:
            category_union.extend(cat_list)
        first["categories"] = list(dict.fromkeys(category_union))

        refs = []
        for ref_list in group["references"]:
            refs.extend(ref_list)
        first["references"] = list(dict.fromkeys(refs))

        first["source_ids"] = json.dumps(
            [{"source": r["source"], "original_id": r["original_id"]} for _, r in group.iterrows()],
            ensure_ascii=False,
        )
        first["sources"] = ";".join(sorted(group["source"].unique()))
        first["match_confidence"] = float(group["match_confidence"].max())
        integrated_rows.append(first)

    corpus = pd.DataFrame(integrated_rows).reset_index(drop=True)
    corpus["text"] = (corpus["title"].fillna("") + ". " + corpus["abstract"].fillna("")).str.strip()
    corpus["text"] = corpus["text"].str.replace(r"\s+", " ", regex=True)

    corpus.to_csv(OUT / "stage1_unified_corpus.csv", index=False)
    pd.DataFrame(duplicate_rows).to_csv(OUT / "stage1_duplicate_candidates.csv", index=False)

    log(f"Stage 1 complete: {len(corpus):,} integrated records")
    log(f"Duplicate candidates: {len(duplicate_rows):,}")
    return corpus


# --------------------------------------------------------------------------------------------------
# STAGE 2 — SEMANTIC AND TEMPORAL SCIENTIFIC KNOWLEDGE REPRESENTATION
# --------------------------------------------------------------------------------------------------

def create_embeddings(texts):
    texts = [safe_str(t) for t in texts]
    if USE_SENTENCE_TRANSFORMERS:
        try:
            from sentence_transformers import SentenceTransformer
            log(f"Generating scientific text embeddings with {EMBEDDING_MODEL}")
            model = SentenceTransformer(EMBEDDING_MODEL)
            embeddings = model.encode(
                texts,
                batch_size=32,
                show_progress_bar=True,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return embeddings.astype(np.float32), "SENTENCE_TRANSFORMERS"
        except Exception as exc:
            log(f"Sentence-transformers unavailable; using TF-IDF. Reason: {exc}")

    log("Generating TF-IDF document vectors as embedding fallback")
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        stop_words="english",
        min_df=1,
    )
    matrix = vectorizer.fit_transform(texts)
    return matrix.toarray().astype(np.float32), "TFIDF_FALLBACK"


def extract_keyphrases(text, top_n=8):
    text = safe_str(text).lower()
    if not text:
        return []
    try:
        vectorizer = CountVectorizer(
            ngram_range=(1, 3),
            stop_words="english",
            max_features=3000,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )
        matrix = vectorizer.fit_transform([text])
        terms = vectorizer.get_feature_names_out()
        counts = matrix.toarray()[0]
        order = np.argsort(counts)[::-1]
        return [terms[i] for i in order[:top_n] if counts[i] > 0]
    except Exception:
        return []


def heuristic_entity_extraction(title, abstract):
    text = f"{safe_str(title)}. {safe_str(abstract)}"
    low = text.lower()

    method_terms = [
        "transformer", "bert", "roberta", "llm", "large language model", "cnn",
        "lstm", "gru", "random forest", "xgboost", "svm", "graph neural network",
        "knowledge graph", "federated learning", "reinforcement learning",
        "deep learning", "machine learning", "neural network", "contrastive learning",
        "retrieval augmented generation", "rag", "diffusion model",
    ]
    dataset_terms = [
        "cifar-10", "cifar-100", "imagenet", "mnist", "coco", "squad",
        "glue", "mmlu", "arxiv", "pubmed", "cora", "citeseer", "ogbn",
        "ciciot2023", "cic-iot2023", "kdd cup", "imdb",
    ]
    problem_terms = [
        "classification", "detection", "prediction", "forecasting", "segmentation",
        "optimization", "recommendation", "question answering", "information retrieval",
        "research gap", "privacy", "security", "explainability", "robustness",
    ]
    limitation_terms = [
        "limitation", "future work", "future research", "however", "remains challenging",
        "not addressed", "lack of", "limited by", "further investigation",
    ]
    finding_terms = [
        "outperform", "improve", "achieve", "demonstrate", "show that",
        "results indicate", "experimental results",
    ]

    return {
        "problems": [x for x in problem_terms if x in low],
        "methods": [x for x in method_terms if x in low],
        "datasets": [x for x in dataset_terms if x in low],
        "limitations": [x for x in limitation_terms if x in low],
        "findings": [x for x in finding_terms if x in low],
        "topics": extract_keyphrases(text, 10),
    }


def llm_extract_paper(paper):
    fallback = heuristic_entity_extraction(paper["title"], paper["abstract"])
    prompt = f"""
Extract structured scientific information from this paper metadata.

Return JSON with keys:
research_objectives, problems, methods, datasets, findings, limitations, future_directions.
Each value must be a short list of strings. Use "Not Reported" when absent.
Do not infer unsupported facts.

TITLE: {paper['title']}
ABSTRACT: {paper['abstract'][:5000]}
"""
    data, mode = llm_json(prompt, fallback)
    if not isinstance(data, dict):
        data = fallback
        mode = "RULE_BASED_FALLBACK"
    data["_extraction_mode"] = mode
    return data


def stage2_build_graph(corpus):
    log("STAGE 2: Generating semantic representations and temporal knowledge graph")

    texts = corpus["text"].fillna("").tolist()
    embeddings, embedding_mode = create_embeddings(texts)
    np.save(OUT / "stage2_paper_embeddings.npy", embeddings)

    corpus = corpus.copy()
    corpus["embedding_index"] = np.arange(len(corpus))
    corpus["extracted_knowledge"] = None
    corpus["topics"] = None
    corpus["methods"] = None
    corpus["datasets_extracted"] = None
    corpus["limitations"] = None
    corpus["findings"] = None
    corpus["extraction_mode"] = None

    graph = nx.MultiDiGraph()
    paper_uid_to_row = {}

    for idx, row in corpus.iterrows():
        uid = row["canonical_paper_uid"]
        paper_uid_to_row[uid] = idx

        graph.add_node(
            uid,
            node_type="Paper",
            title=safe_str(row["title"]),
            year=int(row["year"]) if pd.notna(row["year"]) else -1,
            source=safe_str(row["sources"]),
        )

        for author in row["authors"]:
            aid = stable_id("author", author.lower())
            graph.add_node(aid, node_type="Author", name=author)
            graph.add_edge(uid, aid, relation="AUTHORED_BY")

        for category in row["categories"]:
            cid = stable_id("topic", category.lower())
            graph.add_node(cid, node_type="Topic", name=category)
            graph.add_edge(uid, cid, relation="HAS_CATEGORY")

        for ref in row["references"]:
            ref_text = safe_str(ref)
            if ref_text:
                rid = stable_id("reference", ref_text)
                graph.add_node(rid, node_type="Reference", name=ref_text)
                graph.add_edge(uid, rid, relation="CITES_OBSERVED")

        knowledge = llm_extract_paper(row)
        corpus.at[idx, "extracted_knowledge"] = json.dumps(knowledge, ensure_ascii=False)
        corpus.at[idx, "topics"] = json.dumps(knowledge.get("topics", []), ensure_ascii=False)
        corpus.at[idx, "methods"] = json.dumps(knowledge.get("methods", []), ensure_ascii=False)
        corpus.at[idx, "datasets_extracted"] = json.dumps(knowledge.get("datasets", []), ensure_ascii=False)
        corpus.at[idx, "limitations"] = json.dumps(knowledge.get("limitations", []), ensure_ascii=False)
        corpus.at[idx, "findings"] = json.dumps(knowledge.get("findings", []), ensure_ascii=False)
        corpus.at[idx, "extraction_mode"] = knowledge.get("_extraction_mode", "UNKNOWN")

        entity_groups = [
            ("Topic", knowledge.get("topics", []), "HAS_TOPIC"),
            ("Method", knowledge.get("methods", []), "USES_METHOD"),
            ("Dataset", knowledge.get("datasets", []), "USES_DATASET"),
            ("Problem", knowledge.get("problems", []), "ADDRESSES_PROBLEM"),
            ("Finding", knowledge.get("findings", []), "REPORTS_FINDING"),
            ("Limitation", knowledge.get("limitations", []), "REPORTS_LIMITATION"),
        ]

        for node_type, values, relation in entity_groups:
            for value in values:
                value = safe_str(value)
                if not value or value == "Not Reported":
                    continue
                eid = stable_id(node_type.lower(), value.lower())
                graph.add_node(eid, node_type=node_type, name=value)
                graph.add_edge(uid, eid, relation=relation)

    # Build a lightweight topic cluster assignment from embeddings.
    if len(corpus) >= 2:
        n_clusters = min(N_TOPIC_CLUSTERS, max(2, len(corpus) // 10))
        n_clusters = min(n_clusters, len(corpus))
        try:
            km = MiniBatchKMeans(
                n_clusters=n_clusters,
                random_state=RANDOM_STATE,
                batch_size=min(1024, max(32, len(corpus))),
                n_init=3,
            )
            corpus["topic_cluster"] = km.fit_predict(embeddings)
        except Exception:
            corpus["topic_cluster"] = 0
    else:
        corpus["topic_cluster"] = 0

    # Temporal snapshot label for papers and their relationships.
    corpus["temporal_period"] = corpus["year"].apply(
        lambda y: f"{int(y)//5*5}-{int(y)//5*5+4}" if pd.notna(y) else "YEAR_UNKNOWN"
    )

    nx.write_graphml(graph, OUT / "stage2_knowledge_graph.graphml")

    node_rows = [
        {"node_id": node, **attrs}
        for node, attrs in graph.nodes(data=True)
    ]
    edge_rows = [
        {"source": u, "target": v, **attrs}
        for u, v, attrs in graph.edges(data=True)
    ]
    pd.DataFrame(node_rows).to_csv(OUT / "stage2_graph_nodes.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(OUT / "stage2_graph_edges.csv", index=False)
    corpus.to_csv(OUT / "stage2_enriched_corpus.csv", index=False)

    log(f"Stage 2 complete: {graph.number_of_nodes():,} graph nodes, {graph.number_of_edges():,} edges")
    log(f"Embedding mode: {embedding_mode}")
    return corpus, embeddings, graph, embedding_mode


# --------------------------------------------------------------------------------------------------
# STAGE 3 — NOVELTY 1: EGLI-Net
# HYBRID RETRIEVAL + RRF + GRAPH EVIDENCE + CLAIM-LEVEL VERIFICATION
# --------------------------------------------------------------------------------------------------

def tokenize(text):
    return set(re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", safe_str(text).lower()))


def reciprocal_rank_fusion(rank_lists, k=60):
    scores = defaultdict(float)
    for ranked_ids in rank_lists:
        for rank, uid in enumerate(ranked_ids, start=1):
            scores[uid] += 1.0 / (k + rank)
    return scores


def hybrid_retrieve(query, corpus, embeddings, top_k=TOP_K_RETRIEVAL):
    query = safe_str(query)
    if not query:
        raise ValueError("Research query cannot be empty.")

    docs = corpus["text"].fillna("").tolist()

    # Sparse lexical retrieval
    vectorizer = TfidfVectorizer(
        max_features=40000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    doc_sparse = vectorizer.fit_transform(docs)
    q_sparse = vectorizer.transform([query])
    sparse_scores = cosine_similarity(q_sparse, doc_sparse).ravel()
    sparse_order = np.argsort(sparse_scores)[::-1][:max(top_k * 5, top_k)]

    # Dense semantic retrieval (embedding model used in Stage 2)
    try:
        if embeddings.ndim == 2 and embeddings.shape[1] > 0:
            if USE_SENTENCE_TRANSFORMERS:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(EMBEDDING_MODEL)
                q_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
                dense_scores = cosine_similarity(q_emb.reshape(1, -1), embeddings).ravel()
            else:
                # TF-IDF fallback vectors are not directly query-aligned with the Stage 2 vectorizer.
                # Use the lexical score as a safe fallback instead of comparing incompatible spaces.
                dense_scores = sparse_scores.copy()
        else:
            dense_scores = sparse_scores.copy()
    except Exception:
        dense_scores = sparse_scores.copy()

    dense_order = np.argsort(dense_scores)[::-1][:max(top_k * 5, top_k)]

    sparse_uids = [corpus.iloc[i]["canonical_paper_uid"] for i in sparse_order]
    dense_uids = [corpus.iloc[i]["canonical_paper_uid"] for i in dense_order]
    rrf = reciprocal_rank_fusion([sparse_uids, dense_uids])

    # Merge ranking scores with per-paper source scores.
    rows = []
    uid_to_index = {
        row["canonical_paper_uid"]: i for i, row in corpus.iterrows()
    }
    for uid, score in rrf.items():
        idx = uid_to_index.get(uid)
        if idx is None:
            continue
        row = corpus.iloc[idx]
        rows.append({
            "paper_uid": uid,
            "title": row["title"],
            "year": row["year"],
            "source": row.get("sources", row.get("source", "")),
            "abstract": row["abstract"],
            "text": row["text"],
            "rrf_score": score,
            "sparse_score": float(sparse_scores[idx]),
            "dense_score": float(dense_scores[idx]),
            "evidence_passage": row["abstract"] if safe_str(row["abstract"]) else row["title"],
        })

    result = pd.DataFrame(rows).sort_values("rrf_score", ascending=False).head(top_k)
    if not result.empty:
        result["retrieval_rank"] = np.arange(1, len(result) + 1)
    return result.reset_index(drop=True)


def verify_claims_with_evidence(query, retrieved):
    results = []
    for _, row in retrieved.iterrows():
        passage = safe_str(row["evidence_passage"])
        query_terms = tokenize(query)
        passage_terms = tokenize(passage)
        overlap = len(query_terms & passage_terms) / max(1, len(query_terms))
        status = "SUPPORTED" if overlap >= 0.20 and len(passage) > 50 else "INSUFFICIENT_EVIDENCE"

        results.append({
            "paper_uid": row["paper_uid"],
            "title": row["title"],
            "year": row["year"],
            "source": row["source"],
            "claim_or_query": query,
            "evidence_passage": passage[:3000],
            "lexical_support_score": round(overlap, 4),
            "verification_status": status,
            "verification_method": "LEXICAL_OVERLAP_HEURISTIC",
        })
    return pd.DataFrame(results)


def graph_related_evidence(query, corpus, graph, retrieved):
    query_terms = tokenize(query)
    related = []
    top_uids = set(retrieved["paper_uid"].tolist()) if not retrieved.empty else set()

    for uid in top_uids:
        if uid not in graph:
            continue
        for _, target, data in graph.out_edges(uid, data=True):
            attrs = graph.nodes[target]
            name = safe_str(attrs.get("name", ""))
            if name and (tokenize(name) & query_terms):
                related.append({
                    "paper_uid": uid,
                    "entity_id": target,
                    "entity_type": attrs.get("node_type", "Unknown"),
                    "entity_name": name,
                    "relationship": data.get("relation", "RELATED_TO"),
                })
    return pd.DataFrame(related)


def stage3_egli_net(corpus, embeddings, graph, query):
    log("STAGE 3: EGLI-Net hybrid sparse-dense retrieval and evidence verification")

    retrieved = hybrid_retrieve(query, corpus, embeddings)
    verified = verify_claims_with_evidence(query, retrieved)
    graph_evidence = graph_related_evidence(query, corpus, graph, retrieved)

    knowledge_rows = []
    for _, row in retrieved.iterrows():
        fallback = {
            "research_objective": "Not Reported",
            "problem": "Not Reported",
            "methodology": "Not Reported",
            "datasets": "Not Reported",
            "findings": "Not Reported",
            "limitations": "Not Reported",
            "future_directions": "Not Reported",
        }
        prompt = f"""
Extract the following from the supplied paper abstract only:
research_objective, problem, methodology, datasets, findings, limitations, future_directions.
Return JSON. Use "Not Reported" when the abstract does not explicitly provide the information.
Do not use outside knowledge.

TITLE: {row['title']}
ABSTRACT: {row['abstract'][:5000]}
"""
        extracted, mode = llm_json(prompt, fallback)
        verification = verified[verified["paper_uid"] == row["paper_uid"]]
        verification_status = (
            verification.iloc[0]["verification_status"] if not verification.empty
            else "INSUFFICIENT_EVIDENCE"
        )

        knowledge_rows.append({
            "paper_uid": row["paper_uid"],
            "title": row["title"],
            "year": row["year"],
            "source": row["source"],
            "research_query": query,
            "research_objective": extracted.get("research_objective", "Not Reported"),
            "problem": extracted.get("problem", "Not Reported"),
            "methodology": extracted.get("methodology", "Not Reported"),
            "datasets": extracted.get("datasets", "Not Reported"),
            "findings": extracted.get("findings", "Not Reported"),
            "limitations": extracted.get("limitations", "Not Reported"),
            "future_directions": extracted.get("future_directions", "Not Reported"),
            "evidence_passage": row["evidence_passage"][:3000],
            "verification_status": verification_status,
            "extraction_mode": mode,
        })

    knowledge = pd.DataFrame(knowledge_rows)
    retrieved.to_csv(OUT / "stage3_retrieval_results.csv", index=False)
    verified.to_csv(OUT / "stage3_claim_verification.csv", index=False)
    graph_evidence.to_csv(OUT / "stage3_graph_evidence.csv", index=False)
    knowledge.to_csv(OUT / "stage3_evidence_grounded_knowledge.csv", index=False)

    log(f"Stage 3 complete: {len(retrieved)} papers retrieved")
    return knowledge, retrieved, verified


# --------------------------------------------------------------------------------------------------
# STAGE 4 — MULTI-DIMENSIONAL CANDIDATE RESEARCH GAP DISCOVERY
# --------------------------------------------------------------------------------------------------

def safe_json_list(value):
    try:
        result = json.loads(value) if isinstance(value, str) else value
        return result if isinstance(result, list) else []
    except Exception:
        return []


def stage4_discover_gaps(corpus, knowledge, query):
    log("STAGE 4: Multi-dimensional candidate research gap discovery")

    # Analyze topic / method coverage from the complete integrated corpus.
    topic_counts = Counter()
    method_counts = Counter()
    topic_method_counts = Counter()
    period_topic_counts = Counter()
    topic_years = defaultdict(list)

    for _, row in corpus.iterrows():
        topics = safe_json_list(row.get("topics", "[]"))
        methods = safe_json_list(row.get("methods", "[]"))
        period = safe_str(row.get("temporal_period", "YEAR_UNKNOWN"))

        for topic in topics:
            topic_counts[topic] += 1
            period_topic_counts[(period, topic)] += 1
            if pd.notna(row.get("year")):
                topic_years[topic].append(int(row["year"]))

        for method in methods:
            method_counts[method] += 1

        for topic in set(topics[:8]):
            for method in set(methods[:8]):
                topic_method_counts[(topic, method)] += 1

    # Candidate limitations from query-retrieved knowledge.
    candidates = []
    if knowledge.empty:
        knowledge_records = []
    else:
        knowledge_records = knowledge.to_dict("records")

    for record in knowledge_records:
        limitation = safe_str(record.get("limitations", "Not Reported"))
        if not limitation or limitation == "Not Reported":
            limitation = "No explicit limitation reported in the retrieved abstract"

        title = safe_str(record.get("title"))
        year = record.get("year")
        method = safe_str(record.get("methodology", "Not Reported"))
        topic = query

        # Coverage score: higher when fewer corpus records mention query terms.
        qterms = tokenize(query)
        topic_coverage = sum(
            1 for _, r in corpus.iterrows()
            if qterms & tokenize(r.get("text", ""))
        )
        coverage = topic_coverage / max(1, len(corpus))
        underexplored = 1.0 - min(1.0, coverage)

        candidates.append({
            "candidate_gap_id": stable_id("gap", f"{title}|{limitation}|{query}"),
            "research_topic": topic,
            "candidate_gap": limitation,
            "related_methodology": method,
            "source_paper_uid": record.get("paper_uid"),
            "supporting_publication": title,
            "publication_year": year,
            "evidence_passage": safe_str(record.get("evidence_passage", ""))[:2500],
            "topic_coverage": round(coverage, 4),
            "underexplored_score": round(underexplored, 4),
            "discovery_basis": "RETRIEVED_LIMITATION_AND_CORPUS_COVERAGE",
        })

    # Also create underexplored method-topic candidates from observed corpus entities.
    for (topic, method), count in topic_method_counts.most_common(100):
        if count <= 2:
            candidates.append({
                "candidate_gap_id": stable_id("gap", f"{topic}|{method}|low_coverage"),
                "research_topic": topic,
                "candidate_gap": f"Limited observed literature coverage for the topic-method combination: {topic} + {method}",
                "related_methodology": method,
                "source_paper_uid": "MULTI_PAPER_CORPUS_ANALYSIS",
                "supporting_publication": "Multiple corpus records; inspect source papers",
                "publication_year": np.nan,
                "evidence_passage": "Candidate generated from low observed topic-method co-occurrence. This is not proof of a research gap.",
                "topic_coverage": min(1.0, count / max(1, len(corpus))),
                "underexplored_score": 1.0 - min(1.0, count / max(1, len(corpus))),
                "discovery_basis": "LOW_TOPIC_METHOD_COOCCURRENCE",
            })

    gaps = pd.DataFrame(candidates)
    if gaps.empty:
        gaps = pd.DataFrame(columns=[
            "candidate_gap_id", "research_topic", "candidate_gap", "related_methodology",
            "source_paper_uid", "supporting_publication", "publication_year",
            "evidence_passage", "topic_coverage", "underexplored_score", "discovery_basis"
        ])
    else:
        gaps = gaps.drop_duplicates(subset=["candidate_gap_id"]).head(MAX_GAP_CANDIDATES)
        gaps["citation_connectivity"] = 0.0
        gaps["temporal_signal"] = 0.0
        gaps["contrastive_evidence"] = "Requires manual / LLM review"

        # Simple temporal signal from publication years where available.
        years = pd.to_numeric(corpus["year"], errors="coerce").dropna()
        if len(years) > 0:
            recent_cutoff = years.quantile(0.75)
            gaps["temporal_signal"] = gaps["publication_year"].apply(
                lambda y: 1.0 if pd.notna(y) and y >= recent_cutoff else 0.5
            )

        gaps["candidate_status"] = "CANDIDATE_NOT_VALIDATED"

    gaps.to_csv(OUT / "stage4_candidate_research_gaps.csv", index=False)
    log(f"Stage 4 complete: {len(gaps)} candidate gaps generated")
    return gaps


# --------------------------------------------------------------------------------------------------
# STAGE 5 — NOVELTY 2: TECM-Net MULTI-AGENT GAP VALIDATION
# --------------------------------------------------------------------------------------------------

def run_gap_agent(role, gap, supporting_text, related_titles):
    fallback = {
        "assessment": "INSUFFICIENT_EVIDENCE",
        "reason": "Rule-based fallback cannot establish whether a research gap is genuinely novel.",
        "supporting_evidence": supporting_text[:800],
        "contradictory_evidence": "Not assessed by an external literature search",
        "confidence": 0.30,
    }

    prompt = f"""
You are the {role} in a multi-agent scientific research-gap validation network.

Candidate research gap:
{gap.get('candidate_gap', '')}

Research topic:
{gap.get('research_topic', '')}

Related methodology:
{gap.get('related_methodology', '')}

Available supporting text:
{supporting_text[:5000]}

Related retrieved paper titles:
{related_titles[:30]}

Return JSON with:
assessment (one of SUPPORTED, ALREADY_ADDRESSED, PARTIALLY_SUPPORTED, INSUFFICIENT_EVIDENCE),
reason,
supporting_evidence,
contradictory_evidence,
confidence (0 to 1).

Do not claim an exhaustive literature search. If the available evidence is insufficient, say so.
"""
    return llm_json(prompt, fallback)


def stage5_validate_gaps(gaps, corpus):
    log("STAGE 5: TECM-Net adversarial multi-agent validation")

    if gaps.empty:
        return gaps.copy()

    validated_rows = []
    for _, gap_row in gaps.iterrows():
        gap = gap_row.to_dict()
        query_terms = tokenize(
            f"{gap.get('research_topic', '')} {gap.get('candidate_gap', '')} {gap.get('related_methodology', '')}"
        )

        # Retrieve related records using lexical overlap for counter-evidence candidates.
        scored = []
        for _, paper in corpus.iterrows():
            terms = tokenize(paper.get("text", ""))
            score = len(query_terms & terms) / max(1, len(query_terms))
            if score > 0:
                scored.append((score, paper))
        scored.sort(key=lambda x: x[0], reverse=True)
        related = [p for _, p in scored[:8]]

        supporting_text = "\n\n".join(
            f"TITLE: {p['title']}\nABSTRACT: {safe_str(p['abstract'])[:1200]}"
            for p in related
        )
        related_titles = [p["title"] for p in related]

        agents = {}
        agent_roles = [
            "Literature Evidence Agent",
            "Gap Assessment Agent",
            "Critical Verification Agent",
            "Research Synthesis Agent",
        ]

        for role in agent_roles:
            agents[role], mode = run_gap_agent(role, gap, supporting_text, related_titles)
            agents[role]["execution_mode"] = mode

        assessments = [
            safe_str(agents[role].get("assessment", "INSUFFICIENT_EVIDENCE")).upper()
            for role in agent_roles
        ]
        counts = Counter(assessments)
        majority, votes = counts.most_common(1)[0]

        confidences = []
        for role in agent_roles:
            try:
                confidences.append(float(agents[role].get("confidence", 0.3)))
            except Exception:
                confidences.append(0.3)

        agreement = votes / len(agent_roles)
        uncertainty = 1.0 - (np.mean(confidences) * agreement)
        if all(agents[r].get("execution_mode") == "RULE_BASED_FALLBACK" for r in agent_roles):
            final_status = "INSUFFICIENT_EVIDENCE"
            uncertainty = max(uncertainty, 0.70)
        else:
            final_status = majority if agreement >= 0.50 else "INSUFFICIENT_EVIDENCE"

        # Preserve all agent reports for auditability.
        validated_rows.append({
            **gap,
            "literature_evidence_agent": json.dumps(agents[agent_roles[0]], ensure_ascii=False),
            "gap_assessment_agent": json.dumps(agents[agent_roles[1]], ensure_ascii=False),
            "critical_verification_agent": json.dumps(agents[agent_roles[2]], ensure_ascii=False),
            "research_synthesis_agent": json.dumps(agents[agent_roles[3]], ensure_ascii=False),
            "agent_agreement": round(float(agreement), 4),
            "uncertainty_score": round(float(min(1.0, max(0.0, uncertainty))), 4),
            "validation_status": final_status,
            "validation_execution": (
                "LLM_MULTI_AGENT" if any(
                    agents[r].get("execution_mode") == "LLM" for r in agent_roles
                ) else "RULE_BASED_FALLBACK"
            ),
            "related_counter_evidence_titles": json.dumps(related_titles, ensure_ascii=False),
        })

    result = pd.DataFrame(validated_rows)
    result.to_csv(OUT / "stage5_gap_validation.csv", index=False)
    log(f"Stage 5 complete: {len(result)} gaps assessed")
    return result


# --------------------------------------------------------------------------------------------------
# STAGE 6 — EVIDENCE-AWARE GAP PRIORITIZATION (MCDA)
# --------------------------------------------------------------------------------------------------

def minmax_series(series, default=0.5):
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.notna().sum() == 0:
        return pd.Series([default] * len(series), index=series.index)
    if numeric.max() == numeric.min():
        return pd.Series([default] * len(series), index=series.index)
    return (numeric - numeric.min()) / (numeric.max() - numeric.min())


def estimate_significance(text):
    terms = [
        "critical", "important", "impact", "challenge", "performance",
        "scalability", "security", "privacy", "reliability", "efficiency",
    ]
    low = safe_str(text).lower()
    return min(1.0, sum(term in low for term in terms) / 5.0)


def estimate_feasibility(method):
    method = safe_str(method).lower()
    if method in ["", "not reported"]:
        return 0.45
    complex_terms = ["quantum", "large-scale", "real-time", "multi-agent", "foundation model"]
    penalty = sum(term in method for term in complex_terms) * 0.08
    return max(0.30, min(0.90, 0.75 - penalty))


def stage6_prioritize(validated):
    log("STAGE 6: Evidence-aware MCDA gap prioritization")

    if validated.empty:
        return validated.copy()

    result = validated.copy()

    result["novelty_raw"] = pd.to_numeric(result["underexplored_score"], errors="coerce").fillna(0.5)
    result["significance_raw"] = result["candidate_gap"].apply(estimate_significance)
    result["evidence_raw"] = (
        pd.to_numeric(result["agent_agreement"], errors="coerce").fillna(0.3)
        * (1.0 - pd.to_numeric(result["uncertainty_score"], errors="coerce").fillna(0.7))
    )
    result["feasibility_raw"] = result["related_methodology"].apply(estimate_feasibility)
    result["uncertainty_raw"] = pd.to_numeric(result["uncertainty_score"], errors="coerce").fillna(0.7)

    result["novelty_score"] = minmax_series(result["novelty_raw"])
    result["significance_score"] = minmax_series(result["significance_raw"])
    result["evidence_strength_score"] = minmax_series(result["evidence_raw"])
    result["feasibility_score"] = minmax_series(result["feasibility_raw"])
    result["uncertainty_score_norm"] = minmax_series(result["uncertainty_raw"])

    weights = MCDA_WEIGHTS
    weight_sum = sum(weights.values())
    if not np.isclose(weight_sum, 1.0):
        raise ValueError(f"MCDA weights must sum to 1.0; current sum = {weight_sum}")

    result["priority_score"] = (
        weights["novelty"] * result["novelty_score"]
        + weights["significance"] * result["significance_score"]
        + weights["evidence"] * result["evidence_strength_score"]
        + weights["feasibility"] * result["feasibility_score"]
        - weights["uncertainty"] * result["uncertainty_score_norm"]
    )

    result["priority_score"] = MinMaxScaler().fit_transform(
        result[["priority_score"]]
    ).ravel() if len(result) > 1 else result["priority_score"]

    result = result.sort_values("priority_score", ascending=False).reset_index(drop=True)
    result["priority_rank"] = np.arange(1, len(result) + 1)

    # Weight sensitivity analysis: perturb each weight and renormalize.
    sensitivity_rows = []
    base_weights = dict(weights)
    for weight_name in base_weights:
        for factor in [0.8, 1.0, 1.2]:
            perturbed = dict(base_weights)
            perturbed[weight_name] *= factor
            total = sum(perturbed.values())
            perturbed = {k: v / total for k, v in perturbed.items()}

            score = (
                perturbed["novelty"] * result["novelty_score"]
                + perturbed["significance"] * result["significance_score"]
                + perturbed["evidence"] * result["evidence_strength_score"]
                + perturbed["feasibility"] * result["feasibility_score"]
                - perturbed["uncertainty"] * result["uncertainty_score_norm"]
            )
            order = score.rank(ascending=False, method="min").astype(int)
            for i, row in result.iterrows():
                sensitivity_rows.append({
                    "candidate_gap_id": row["candidate_gap_id"],
                    "perturbed_weight": weight_name,
                    "factor": factor,
                    "rank": int(order.iloc[i]),
                    "score": float(score.iloc[i]),
                })

    pd.DataFrame(sensitivity_rows).to_csv(OUT / "stage6_weight_sensitivity.csv", index=False)
    result.to_csv(OUT / "stage6_prioritized_research_gaps.csv", index=False)

    log(f"Stage 6 complete: {len(result)} gaps ranked")
    return result


# --------------------------------------------------------------------------------------------------
# STAGE 7 — EVIDENCE-GROUNDED FUTURE RESEARCH QUESTION AND EXPERIMENTAL PLANNING
# --------------------------------------------------------------------------------------------------

def generate_research_plan(gap):
    fallback = {
        "validated_research_gap": gap.get("candidate_gap", "Not Reported"),
        "research_questions": [
            f"How can the limitation concerning {gap.get('research_topic', 'the identified topic')} be addressed?"
        ],
        "research_objectives": [
            "Investigate the identified limitation using a reproducible experimental design."
        ],
        "recommended_methodologies": [
            gap.get("related_methodology", "Select methodology after reviewing supporting publications.")
        ],
        "suggested_datasets": ["Not Reported - requires evidence-based dataset selection"],
        "baseline_models": ["Select baselines from closely related retrieved publications"],
        "evaluation_metrics": ["Select metrics according to the research task"],
        "experimental_design": [
            "Define train/validation/test splits",
            "Compare against established baselines",
            "Perform repeated runs and report mean and standard deviation",
        ],
        "ablation_studies": [
            "Remove each proposed component individually and measure its contribution"
        ],
        "expected_research_contributions": [
            "A reproducible method addressing the identified limitation"
        ],
        "potential_risks_and_limitations": [
            "The candidate gap requires further expert and literature verification"
        ],
        "evidence_verification": "RULE_BASED_TEMPLATE_NOT_LLM_VERIFIED",
    }

    prompt = f"""
Create a cautious future research plan based only on this validated candidate record.
Do not invent supporting citations, datasets, or proven results.
If a dataset or baseline is not justified by the evidence, state that it requires further selection.
Return JSON with keys:
validated_research_gap, research_questions, research_objectives,
recommended_methodologies, suggested_datasets, baseline_models,
evaluation_metrics, experimental_design, ablation_studies,
expected_research_contributions, potential_risks_and_limitations.

Candidate:
{json.dumps(gap, ensure_ascii=False, default=str)[:7000]}
"""
    plan, mode = llm_json(prompt, fallback)
    if not isinstance(plan, dict):
        plan = fallback
        mode = "RULE_BASED_FALLBACK"
    plan["evidence_verification"] = mode
    plan["candidate_gap_id"] = gap.get("candidate_gap_id")
    plan["priority_rank"] = gap.get("priority_rank")
    plan["priority_score"] = gap.get("priority_score")
    plan["validation_status"] = gap.get("validation_status")
    plan["supporting_publication"] = gap.get("supporting_publication")
    plan["source_paper_uid"] = gap.get("source_paper_uid")
    plan["evidence_passage"] = gap.get("evidence_passage")
    return plan


def stage7_generate_plans(prioritized, max_plans=10):
    log("STAGE 7: Generating evidence-grounded future research plans")

    # Only validated / partially supported gaps are eligible for the main plan list.
    eligible = prioritized[
        prioritized["validation_status"].isin(["SUPPORTED", "PARTIALLY_SUPPORTED"])
    ].copy()

    # If fallback-only execution produced no eligible gaps, retain top candidates but clearly mark them.
    if eligible.empty:
        log("No sufficiently validated gaps; generating review-required plans from top-ranked candidates.")
        eligible = prioritized.head(min(max_plans, len(prioritized))).copy()
        eligible["planning_warning"] = "REQUIRES_EXPERT_VALIDATION_BEFORE_USE"

    eligible = eligible.head(max_plans)
    plans = [generate_research_plan(row.to_dict()) for _, row in eligible.iterrows()]

    save_json(plans, OUT / "stage7_future_research_plans.json")
    log(f"Stage 7 complete: {len(plans)} research plans generated")
    return plans


# --------------------------------------------------------------------------------------------------
# MAIN PIPELINE
# --------------------------------------------------------------------------------------------------

def main():
    start = time.time()

    print("=" * 100)
    print("7-STAGE EVIDENCE-GROUNDED SCIENTIFIC LITERATURE INTELLIGENCE PIPELINE")
    print("=" * 100)

    research_query = input(
        "\nEnter your scientific research topic / query: "
    ).strip()

    if not research_query:
        raise ValueError("Research topic / query is required.")

    # Stage 1
    corpus = stage1_integrate()

    # Stage 2
    corpus, embeddings, graph, embedding_mode = stage2_build_graph(corpus)

    # Stage 3
    knowledge, retrieved, verified = stage3_egli_net(
        corpus, embeddings, graph, research_query
    )

    # Stage 4
    candidate_gaps = stage4_discover_gaps(corpus, knowledge, research_query)

    # Stage 5
    validated_gaps = stage5_validate_gaps(candidate_gaps, corpus)

    # Stage 6
    prioritized_gaps = stage6_prioritize(validated_gaps)

    # Stage 7
    research_plans = stage7_generate_plans(prioritized_gaps)

    summary = {
        "research_query": research_query,
        "dblp_path": DBLP_PATH,
        "arxiv_path": ARXIV_PATH,
        "integrated_papers": int(len(corpus)),
        "retrieved_papers": int(len(retrieved)),
        "candidate_gaps": int(len(candidate_gaps)),
        "validated_gap_records": int(len(validated_gaps)),
        "prioritized_gaps": int(len(prioritized_gaps)),
        "research_plans": int(len(research_plans)),
        "embedding_mode": embedding_mode,
        "llm_enabled": bool(LLM_CLIENT is not None),
        "validation_note": (
            "LLM-based only where API calls succeeded. Check execution_mode columns. "
            "Rule-based fallback outputs are not expert-validated."
        ),
        "runtime_seconds": round(time.time() - start, 2),
    }
    save_json(summary, OUT / "run_summary.json")

    print("\n" + "=" * 100)
    print("PIPELINE EXECUTION COMPLETED")
    print("=" * 100)
    print(json.dumps(summary, indent=2))
    print(f"\nAll outputs saved to: {OUT.resolve()}")


if __name__ == "__main__":
    main()
