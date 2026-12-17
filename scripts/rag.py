"""Recherche multilingue et préparation du prompt pour Llama 3.1 + LoRA."""

import numpy as np

DATASET_REPO = "kgueye001/african-health-qa-data"

K_PAR_LANGUE = {
    'Eng_Uga': 10, 'Eng_Gha': 10, 'Aka_Gha': 8,
    'Eng_Eth': 8, 'Lug_Uga': 5, 'Swa_Ken': 5,
    'Amh_Eth': 5, 'Eng_Ken': 5,
}

SYSTEM_PROMPT = (
    "You are a helpful multilingual medical assistant. "
    "Answer health questions accurately and completely in the language specified. "
    "Use the provided contexts if relevant to improve your answer."
)


def make_messages(question, language, answers):
    contexts = []
    for i, ctx in enumerate(answers, 1):
        if ctx and str(ctx).strip():
            contexts.append(f"Context {i}: {str(ctx).strip()}")
    user_content = f"Language: {language}\n"
    if contexts:
        user_content += "\n".join(contexts) + "\n"
    user_content += f"Question: {question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


class RAG:
    """Créer rag = RAG.from_hub() puis appeler rag.build_messages(question, language)."""

    def __init__(self, embedder, reranker, faiss_index):
        self.embedder = embedder
        self.reranker = reranker
        self.faiss_index = faiss_index

    @classmethod
    def from_hub(cls):
        """Charge le corpus, les vecteurs précalculés et les modèles de recherche."""
        import faiss
        import pandas as pd
        from FlagEmbedding import BGEM3FlagModel
        from huggingface_hub import hf_hub_download
        from sentence_transformers import CrossEncoder

        # L’ordre Train puis Val doit correspondre aux lignes des vecteurs.
        full_df = pd.concat(
            [pd.read_csv(f"hf://datasets/{DATASET_REPO}/{split}.csv")
             for split in ("Train", "Val")],
            ignore_index=True,
        ).rename(columns={"input": "question", "output": "answer", "subset": "language"})
        emb_path = hf_hub_download(
            repo_id=DATASET_REPO, filename="bgem3_embeddings.npz", repo_type="dataset"
        )
        faiss_index = {}
        with np.load(emb_path) as embeddings_npz:
            for langue, subset in full_df.groupby("language"):
                vecs = embeddings_npz[f"emb_{langue}"].astype(np.float32)
                if len(vecs) != len(subset):
                    raise ValueError(f"Nombre de vecteurs incompatible avec le corpus {langue}")
                idx = faiss.IndexFlatIP(vecs.shape[1])
                idx.add(vecs)
                faiss_index[langue] = {
                    "index": idx,
                    "answers": subset["answer"].fillna("").tolist(),
                    "questions": subset["question"].fillna("").tolist(),
                }
        embedder = BGEM3FlagModel("BAAI/bge-m3", use_fp16=False, device="cpu")
        reranker = CrossEncoder(
            "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", max_length=256, device="cpu"
        )
        return cls(embedder, reranker, faiss_index)

    def encode_query(self, texts, batch_size=8):
        """Encode et normalise les questions pour la recherche par similarité."""
        all_vecs = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            output = self.embedder.encode(
                batch, batch_size=batch_size, max_length=512,
                return_dense=True, return_sparse=False, return_colbert_vecs=False
            )
            vecs = np.array(output['dense_vecs'], dtype=np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / (norms + 1e-8)
            all_vecs.append(vecs)
        return np.vstack(all_vecs)

    def retrieve_top3(self, question, langue, max_sim=0.999):
        """Renvoie au plus trois couples (extrait de réponse, score de reclassement)."""
        if langue not in self.faiss_index:
            return []
        idx_data = self.faiss_index[langue]
        K = K_PAR_LANGUE.get(langue, 5)
        q_vec = self.encode_query([question])
        sims, idxs = idx_data['index'].search(q_vec, k=min(K * 3, len(idx_data['questions'])))
        sims, idxs = sims[0], idxs[0]
        candidats = []
        for sim, i in zip(sims, idxs):
            if i < 0 or sim < 0.10 or sim >= max_sim:
                continue
            if idx_data['questions'][i].strip() == question.strip():
                continue
            candidats.append((idx_data['questions'][i], idx_data['answers'][i], float(sim)))
            if len(candidats) >= K:
                break
        if not candidats:
            return []
        scores = self.reranker.predict([[question, c[0]] for c in candidats], batch_size=8)
        ranked = sorted(zip(scores, candidats), reverse=True, key=lambda x: x[0])
        return [(str(c[1])[:200], float(s)) for s, c in ranked[:3]]

    def build_messages(self, question, language):
        """Prépare les messages système et utilisateur avec les contextes retenus."""
        top3 = self.retrieve_top3(question, language)
        return make_messages(question, language, [answer for answer, _ in top3])
