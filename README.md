---
Installazione (da terminale):
    pip install -U sentence-transformers numpy

Esempio d'uso:
    python bert-map.py
---

## Introduzione a BERT

BERT non è una persona, è l'acronimo di **Bidirectional Encoder Representations from Transformers**. È stato il "modello rivoluzione" creato da Google nel 2018 che ha cambiato per sempre il modo in cui le macchine leggono il linguaggio umano.

Ecco chi è BERT "caratterialmente" e perché è importante per la nostra "mappa":

### 1. Il suo superpotere: Il contesto (Bidirezionale) ↔️

Prima di BERT, i modelli leggevano il testo come noi: da sinistra a destra. Se leggevano la parola "pesca", non sapevano se fosse un frutto o un'attività sportiva finché non arrivavano alla fine della frase.

**BERT invece legge tutto insieme.** Guarda a sinistra e a destra di ogni parola contemporaneamente.

**Esempio:** "Vado a pesca nel fiume".

BERT analizza "pesca" guardando "fiume" e capisce subito che stiamo parlando di canne e ami, non di frutti.

### 2. Come ha imparato? (Il gioco dei "buchetti") 🕳️

Per creare la sua famosa "mappa" (il vocabolario), Google ha fatto studiare a BERT l'intera Wikipedia e migliaia di libri. Come? Giocando a "Riempi lo spazio vuoto" (tecnicamente si chiama **Masked Language Modeling**).

Gli davano una frase come:

```
"Il gatto è sul [MASK] che dorme."
```

BERT doveva indovinare la parola mancante milioni di volte. Sbagliando e riprovando, ha capito quali parole stanno bene insieme e ha costruito il suo dizionario perfetto.

### 3. Perché usiamo quasi sempre lui come esempio?

BERT è diventato lo standard (il "prezzemolo" dell'AI) perché:

- **È Open Source:** Google ha rilasciato il codice e la "mappa" gratis per tutti.
- **È un tuttofare:** Puoi prenderlo e "specializzarlo" (fine-tuning) per classificare email, rispondere a domande o analizzare contratti legali.
- **Esiste in tutte le lingue:** Esiste BERT-base (inglese), BERT-base-italian, e persino versioni multilingue che conoscono 100 lingue contemporaneamente.

### In sintesi

- BERT è il "cervello pre-addestrato" che usa la mappa che stavamo studiando.
- Il Tokenizer è il suo traduttore (trasforma le parole in ID).
- BERT è l'intelligenza che riceve quegli ID e capisce il senso della frase.

Immaginalo come un **bibliotecario sapientissimo** che ha letto tutto, ma che per parlarti ha bisogno che tu gli passi dei bigliettini con sopra i numeri della sua mappa personale.

---

## Come BERT Processa il Testo

Se noi scriviamo: "Il gatto dorme.", il Tokenizer non si limita a cercare le parole nella mappa, ma aggiunge dei **Token Speciali** che servono a BERT come segnali stradali.

Ecco come appare la frase "nuda" e come la vede BERT dopo il passaggio dal Tokenizer:

### 1. I Segnali Stradali ([CLS] e [SEP])

Il Tokenizer trasforma la frase così:

```
[CLS] Il gatto dorme [SEP]
```

- **[CLS] (Classification):** È sempre il primo token. Serve a BERT per dire: "Ok, qui inizia una sequenza". Se dobbiamo classificare la frase (es. è positiva o negativa?), BERT concentra tutta la sua "opinione" su questo specifico punto.

- **[SEP] (Separator):** Serve a indicare la fine della frase. È fondamentale quando diamo a BERT due frasi insieme (es. Domanda e Risposta), perché gli dice dove finisce una e inizia l'altra.

### 2. La traduzione in ID (Dalla Mappa)

Supponiamo che nella mappa di BERT (il famoso `vocab.txt` di cui parlavamo):

- `[CLS]` sia alla riga 101
- `Il` sia alla riga 1103
- `gatto` sia alla riga 15420
- `dorme` sia alla riga 8902
- `[SEP]` sia alla riga 102

Il risultato finale che arriva al "cervello" di BERT è questa lista di numeri:

```
[101, 1103, 15420, 8902, 102]
```

### 3. Sotto al cofano: Gli "Input IDs" e le "Attention Masks"

Quando usi il codice Python, il Tokenizer non ti restituisce solo i numeri, ma un dizionario con due liste principali. Vediamole "dal vivo":

```python
{
    'input_ids': [101, 1103, 15420, 8902, 102],
    'attention_mask': [1, 1, 1, 1, 1]
}
```

**Cos'è la `attention_mask`?**

È una serie di `1` che dice a BERT: "Ehi, questi numeri sono parole vere, prestaci attenzione!".

Se la frase fosse stata più corta del previsto, il Tokenizer avrebbe aggiunto degli zeri (Padding) alla fine. Gli zeri dicono a BERT: "Qui non c'è niente, ignora questa parte".

---

## Gestire Due Frasi Insieme

Se vogliamo dare a BERT due frasi insieme, il Tokenizer le "incolla" in un'unica lunga riga, usando il `[SEP]` per dividerle.

Ecco lo schema che userebbe il Tokenizer:

```
[CLS] + Frase A + [SEP] + Frase B + [SEP]
```

### Esempio pratico:

- Frase 1: "Il gatto dorme"
- Frase 2: "Il cane corre"

Il risultato finale per BERT sarà:

```
[CLS] Il gatto dorme [SEP] Il cane corre [SEP]
```

Tradotto nei codici della mappa (usando numeri inventati per semplicità):

```
[101, 110, 500, 800, 102, 110, 600, 900, 102]
```

### A cosa serve questo trucco?

BERT è stato progettato per risolvere compiti complessi, come:

- **Domanda e Risposta:** Frase A è la domanda, Frase B è il testo dove cercare la risposta.
- **Confronto:** La Frase B è la continuazione logica della Frase A?

Grazie a quel `102` (il codice di `[SEP]`) messo nel mezzo, i neuroni di BERT capiscono istantaneamente: "Ok, fino a qui si parlava del gatto, da qui in poi si parla del cane".

### Metafora del Separatore

Immagina il `[SEP]` come un **muro di mattoni** o un punto molto marcato che separa due stanze.

---

## Un ultimo pezzetto del puzzle: i "Segment IDs"

Per essere ancora più sicuro, il Tokenizer crea anche una terza lista di numeri (chiamata `token_type_ids`) che dice:

- `0` per tutte le parole della **Frase A**.
- `1` per tutte le parole della **Frase B**.

Quindi BERT ha **tre livelli di informazione**:

1. I numeri della mappa (cosa significano le parole).
2. La maschera di attenzione (quali sono parole vere e quali spazi vuoti).
3. I segmenti (di quale frase fa parte ogni parola).

---

## La Mappa Fisica: vocab.txt

Quando parliamo di "mappa di BERT" (o di qualsiasi altro modello), non stiamo parlando di un concetto astratto, ma di un **file fisico** che viene scaricato sul tuo computer.

Ecco esattamente cos'è, come si chiama e cosa c'è scritto dentro.

### 1. Il file fisico: vocab.txt

Se vai su Hugging Face e cerchi un modello BERT (ad esempio `bert-base-italian-xxl-cased`), troverai nella sezione "Files" un file chiamato `vocab.txt`.

Questa è la "mappa". Se lo aprissi con il Blocco Note, vedresti una lista lunghissima di parole e frammenti, uno per riga. Ecco un esempio di come appare l'inizio di quel file:

```plaintext
[PAD]
[UNK]
[CLS]
[SEP]
[MASK]
!
"
#
$
%
&
...
casa
albero
succo
##ndo
##mente
```

### 2. Perché è una "mappa"?

È una mappa perché **la posizione della parola nel file corrisponde al suo ID**.

- La parola alla riga 0 ha ID 0.
- La parola alla riga 100 ha ID 100.
- Se la parola "succo" si trova alla riga 2450, allora il numero (ID) che il modello userà per "succo" sarà 2450.

Quando usi `from_pretrained("bert-base-italian-cased")`, la libreria scarica questo file e lo carica in un oggetto Python (una classe chiamata `BertTokenizer`).

### 3. Sotto al cofano: La classe Tokenizer

Immagina la classe Python come un traduttore che ha questo file `vocab.txt` sempre aperto davanti a sé.

```python
# Semplificando al massimo, ecco come funziona "dentro":

class MappaDiBert:
    def __init__(self, percorso_file_vocab):
        # Legge il file e crea un dizionario Python
        # {"casa": 10, "succo": 20, ...}
        self.mappa = caricamento_file(percorso_file_vocab)

    def converti_testo_in_numeri(self, testo):
        parole = testo.split()
        numeri = []
        for p in parole:
            id_numero = self.mappa.get(p)
            numeri.append(id_numero)
        return numeri
```

### 4. Le tre componenti chiave che scarichi

Quando fai `from_pretrained`, non scarichi solo il `vocab.txt`, ma un pacchetto completo:

- **vocab.txt:** La lista delle parole (la mappa vera e propria).
- **tokenizer_config.json:** Le istruzioni (es: "Trasforma tutto in minuscolo prima di cercare nella mappa? Sì/No").
- **special_tokens_map.json:** Ti dice quali sono i "segnali stradali", come `[CLS]` per dire al modello "inizia la frase" o `[SEP]` per dire "la frase è finita".

---

## Conclusione

**In sintesi:** La mappa di BERT è un elenco ordinato di circa 30.000 parole/pezzi di parole. Il modello non sa cos'è una "mela", sa solo che deve attivare i suoi calcoli quando riceve l'input numero X, che è la posizione di "mela" in quella lista.

È più chiaro ora dove si trova fisicamente questa "mappa" e come viene usata dal codice?

LIMITI
Il limite del metodo di BERT (i buchi) è che il modello diventa un ottimo "critico letterario" ma un pessimo "scrittore". BERT è bravissimo a dirti se una parola è giusta in una frase già scritta, ma non sa come iniziare a scrivere un saggio da zero.
Ad esempio ChatGPT (famiglia GPT) è stato progettato per creare:

Tu gli dai un input (prompt).

Lui genera la prima parola.

Poi usa la prima parola per generare la seconda, e così via.

Questo processo si chiama Auto-regressivo. Se ChatGPT usasse il metodo dei buchi di BERT, dovrebbe avere già tutta la frase davanti per poter "coprire" delle parti e indovinarle. Ma siccome ChatGPT la frase deve inventarsela, non può usare i buchi!

1. BERT: La probabilità "In mezzo" (Logica Bidirezionale)

La matematica di BERT si basa sulla connessione totale.
Quando BERT analizza una parola, i suoi calcoli prendono i numeri di tutte le parole della frase (quelle a destra e quelle a sinistra) e li mescolano insieme.

Matematicamente: Per calcolare il vettore della parola X, BERT usa una funzione che riceve come input l'intera sequenza contemporaneamente.

A cosa serve: Questa logica serve per creare una rappresentazione densa di "significato". Se la parola è "pesca", la matematica di BERT la sposterà verso il concetto di "frutto" se vede "mangiare" a sinistra, o verso "sport" se vede "fiume" a destra.
