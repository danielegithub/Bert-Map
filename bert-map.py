"""
Semplice demo "mappa" di BERT (embedding) — `bert-map.py`

Cosa fa:
- usa `sentence-transformers` per ottenere embedding di frasi
- calcola la matrice di similarità (cosine) fra gli embedding
- stampa una tabella leggibile con i valori di similarità

Installazione (da terminale):
    pip install -U sentence-transformers numpy

Esempio d'uso:
    python bert-map.py

Spiegazione breve:
La "mappa di BERT" qui è intesa come lo spazio degli embedding: frasi semanticamente
simili hanno vettori vicini — la matrice di similarità mostra quanto ogni coppia
è semanticamente correlata (valori fra -1 e 1, tipicamente 0..1 per embedding).
"""

from sentence_transformers import SentenceTransformer
import numpy as np


def compute_embeddings(texts, model_name: str = "all-MiniLM-L6-v2") -> np.ndarray:
    """Restituisce gli embedding (numpy array) per la lista di frasi."""
    model = SentenceTransformer(model_name)
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings


def cosine_sim_matrix(emb: np.ndarray) -> np.ndarray:
    """Calcola la matrice di similarità coseno in modo numericamente stabile."""
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1e-8
    emb_norm = emb / norms
    return np.dot(emb_norm, emb_norm.T)


def format_similarity_table(texts, sim_matrix, width: int = 22) -> str:
    """Restituisce una stringa con la tabella di similarità formattata."""
    n = len(texts)
    # intestazioni (testo troncato)
    labels = [t if len(t) <= width - 3 else t[: width - 6] + "..." for t in texts]
    header = "".ljust(width) + " | " + " | ".join(l.ljust(8) for l in labels)
    sep = "-" * len(header)
    rows = [header, sep]
    for i in range(n):
        row = labels[i].ljust(width) + " | " + " | ".join(f"{sim_matrix[i,j]:.3f}".ljust(8) for j in range(n))
        rows.append(row)
    return "\n".join(rows)


if __name__ == "__main__":
    # Piccola demo minima (3-5 frasi)
    texts = [
        "Il gatto è sul tappeto.",
        "Un cane corre nel parco.",
        "Il felino dorme sul tappeto.",
        "Stasera c'è una partita di calcio.",
    ]

    print("Calcolo embedding con sentence-transformers (modello all-MiniLM-L6-v2)…")
    emb = compute_embeddings(texts)

    sim = cosine_sim_matrix(emb)

    print("\nTabella di similarità (cosine):\n")
    print(format_similarity_table(texts, sim))

    # Mostra per ogni frase la frase più simile (escluso se stessa)
    most_similar = np.argsort(-sim + np.eye(len(sim)) * 10)[:, 1]
    print("\nFrase → frase più simile:")
    for i, j in enumerate(most_similar):
        print(f"- ({i}) '{texts[i]}'  →  ({j}) '{texts[j]}'  [sim={sim[i,j]:.3f}]")
