"""Configurazione condivisa: percorsi, chiave API, lista degli artisti, modelli e limiti."""
import os
from pathlib import Path

from dotenv import load_dotenv

# --- Percorsi -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent          # 5_RAG/
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
IMAGES_DIR = DATA_RAW / "images"
RECORDS_FILE = DATA_RAW / "records.jsonl"
AGENTS_FILE = DATA_RAW / "agents.jsonl"
CORPUS_FILE = DATA_PROCESSED / "corpus.parquet"
CHROMA_DIR = DATA_PROCESSED / "chroma"
EMB_CACHE_DIR = DATA_PROCESSED / "embeddings"
FIGURES_DIR = ROOT / "figures"
TABLES_DIR = ROOT / "tables"
TEST_SET_FILE = Path(__file__).resolve().parent / "test_set.json"

# --- Chiave API ---------------------------------------------------------------
load_dotenv(ROOT / "api-key.env")


def europeana_key() -> str:
    key = os.getenv("EUROPEANA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("EUROPEANA_API_KEY mancante in 5_RAG/api-key.env")
    return key


# --- Parametri di raccolta ------------------------------------------------------
CAP_PER_ARTIST = 300            # numero massimo di record per artista
REQUESTS_PER_SECOND = 5
DOWNLOAD_WORKERS = 8
WIKIPEDIA_MAX_CHARS = 8000      # parte iniziale della voce di Wikipedia tenuta per ogni artista
USER_AGENT = "DataScienceRAG/0.1 (progetto universitario; python-requests)"

# --- Modelli --------------------------------------------------------------------
TEXT_EMB_MODEL = "intfloat/multilingual-e5-base"
CLIP_IMAGE_MODEL = "sentence-transformers/clip-ViT-B-32"
CLIP_TEXT_MODEL = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
# gemma3:12b richiede una GPU (circa 6 s per risposta su RTX 5080); su sola CPU usare
# RAG_LLM_MODEL=gemma3:4b (circa 2 minuti per risposta)
LLM_MODEL = os.getenv("RAG_LLM_MODEL", "gemma3:12b")
LLM_NUM_CTX = 8192
OLLAMA_URL = os.getenv("OLLAMA_HOST", "http://localhost:11434")

# --- Parametri di retrieval -------------------------------------------------------
K_TEXT = 8
K_IMAGE = 8
K_FUSED = 5           # record passati all'LLM
K_BIO = 2             # frammenti di biografia passati all'LLM
MAX_IMAGES_LLM = 3
RRF_K = 60
# peso di ciascuna classifica nella fusione RRF (scelto con 5_valutazione.py)
RRF_WEIGHTS = {"testo": 1.0, "immagini": 1.0, "bm25": 1.0}

# --- Artisti ----------------------------------------------------------------------
# chiave -> nome canonico, varianti cercate nel campo "who", anno di nascita
# (usato per riconoscere l'entità giusta nell'Entity API), periodo e movimento.
ARTISTS = {
    # Gotico / Proto-Rinascimento
    "cimabue": dict(nome="Cimabue", varianti=["Cimabue"], nascita=1240,
                    periodo="Gotico / Proto-Rinascimento", movimento="Pittura gotica"),
    "duccio": dict(nome="Duccio di Buoninsegna", varianti=["Duccio di Buoninsegna", "Duccio"], nascita=1255,
                   periodo="Gotico / Proto-Rinascimento", movimento="Scuola senese"),
    "giotto": dict(nome="Giotto", varianti=["Giotto", "Giotto di Bondone"], nascita=1267,
                   periodo="Gotico / Proto-Rinascimento", movimento="Proto-Rinascimento"),
    "simone_martini": dict(nome="Simone Martini", varianti=["Simone Martini"], nascita=1284,
                           periodo="Gotico / Proto-Rinascimento", movimento="Scuola senese"),
    "lorenzetti": dict(nome="Ambrogio Lorenzetti", varianti=["Ambrogio Lorenzetti"], nascita=1290,
                       periodo="Gotico / Proto-Rinascimento", movimento="Scuola senese"),
    # Primo Rinascimento
    "donatello": dict(nome="Donatello", varianti=["Donatello"], nascita=1386,
                      periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "beato_angelico": dict(nome="Beato Angelico", varianti=["Beato Angelico", "Fra Angelico"], nascita=1395,
                           periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "paolo_uccello": dict(nome="Paolo Uccello", varianti=["Paolo Uccello"], nascita=1397,
                          periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "masaccio": dict(nome="Masaccio", varianti=["Masaccio"], nascita=1401,
                     periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "filippo_lippi": dict(nome="Filippo Lippi", varianti=["Filippo Lippi", "Fra Filippo Lippi"], nascita=1406,
                          periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "piero_della_francesca": dict(nome="Piero della Francesca", varianti=["Piero della Francesca"], nascita=1415,
                                  periodo="Primo Rinascimento", movimento="Rinascimento"),
    "antonello": dict(nome="Antonello da Messina", varianti=["Antonello da Messina"], nascita=1430,
                      periodo="Primo Rinascimento", movimento="Rinascimento"),
    "giovanni_bellini": dict(nome="Giovanni Bellini", varianti=["Giovanni Bellini"], nascita=1430,
                             periodo="Primo Rinascimento", movimento="Rinascimento veneziano"),
    "mantegna": dict(nome="Andrea Mantegna", varianti=["Andrea Mantegna", "Mantegna"], nascita=1431,
                     periodo="Primo Rinascimento", movimento="Rinascimento padovano"),
    "botticelli": dict(nome="Sandro Botticelli", varianti=["Sandro Botticelli", "Botticelli"], nascita=1445,
                       periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "perugino": dict(nome="Perugino", varianti=["Perugino", "Pietro Perugino", "Pietro Vannucci"], nascita=1446,
                     periodo="Primo Rinascimento", movimento="Rinascimento umbro"),
    "ghirlandaio": dict(nome="Domenico Ghirlandaio", varianti=["Domenico Ghirlandaio"], nascita=1448,
                        periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "filippino_lippi": dict(nome="Filippino Lippi", varianti=["Filippino Lippi"], nascita=1457,
                            periodo="Primo Rinascimento", movimento="Rinascimento fiorentino"),
    "signorelli": dict(nome="Luca Signorelli", varianti=["Luca Signorelli"], nascita=1450,
                       periodo="Primo Rinascimento", movimento="Rinascimento"),
    "pinturicchio": dict(nome="Pinturicchio", varianti=["Pinturicchio", "Bernardino di Betto"], nascita=1454,
                         periodo="Primo Rinascimento", movimento="Rinascimento umbro"),
    # Alto Rinascimento
    "leonardo": dict(nome="Leonardo da Vinci", varianti=["Leonardo da Vinci"], nascita=1452,
                     periodo="Alto Rinascimento", movimento="Alto Rinascimento"),
    "michelangelo": dict(nome="Michelangelo Buonarroti", varianti=["Michelangelo Buonarroti", "Michelangelo"],
                         nascita=1475, periodo="Alto Rinascimento", movimento="Alto Rinascimento"),
    "giorgione": dict(nome="Giorgione", varianti=["Giorgione"], nascita=1477,
                      periodo="Alto Rinascimento", movimento="Rinascimento veneziano"),
    "raffaello": dict(nome="Raffaello Sanzio", varianti=["Raffaello Sanzio", "Raffaello", "Raphael"], nascita=1483,
                      periodo="Alto Rinascimento", movimento="Alto Rinascimento"),
    "tiziano": dict(nome="Tiziano Vecellio", varianti=["Tiziano Vecellio", "Tiziano", "Titian"], nascita=1488,
                    periodo="Alto Rinascimento", movimento="Rinascimento veneziano"),
    "correggio": dict(nome="Correggio", varianti=["Antonio Allegri", "Correggio"], nascita=1489,
                      periodo="Alto Rinascimento", movimento="Rinascimento emiliano"),
    "andrea_del_sarto": dict(nome="Andrea del Sarto", varianti=["Andrea del Sarto"], nascita=1486,
                             periodo="Alto Rinascimento", movimento="Rinascimento fiorentino"),
    "lotto": dict(nome="Lorenzo Lotto", varianti=["Lorenzo Lotto"], nascita=1480,
                  periodo="Alto Rinascimento", movimento="Rinascimento veneziano"),
    "sebastiano_del_piombo": dict(nome="Sebastiano del Piombo", varianti=["Sebastiano del Piombo"], nascita=1485,
                                  periodo="Alto Rinascimento", movimento="Rinascimento romano"),
    "raimondi": dict(nome="Marcantonio Raimondi", varianti=["Marcantonio Raimondi"], nascita=1480,
                     periodo="Alto Rinascimento", movimento="Incisione di riproduzione"),
    # Manierismo
    "pontormo": dict(nome="Pontormo", varianti=["Jacopo da Pontormo", "Pontormo"], nascita=1494,
                     periodo="Manierismo", movimento="Manierismo"),
    "parmigianino": dict(nome="Parmigianino", varianti=["Parmigianino"], nascita=1503,
                         periodo="Manierismo", movimento="Manierismo"),
    "bronzino": dict(nome="Agnolo Bronzino", varianti=["Agnolo Bronzino", "Bronzino"], nascita=1503,
                     periodo="Manierismo", movimento="Manierismo"),
    "tintoretto": dict(nome="Tintoretto", varianti=["Tintoretto", "Jacopo Robusti"], nascita=1518,
                       periodo="Manierismo", movimento="Rinascimento veneziano"),
    "veronese": dict(nome="Paolo Veronese", varianti=["Paolo Veronese", "Paolo Caliari"], nascita=1528,
                     periodo="Manierismo", movimento="Rinascimento veneziano"),
    "giulio_romano": dict(nome="Giulio Romano", varianti=["Giulio Romano", "Giulio Pippi"], nascita=1499,
                          periodo="Manierismo", movimento="Manierismo"),
    "jacopo_bassano": dict(nome="Jacopo Bassano", varianti=["Jacopo Bassano", "Jacopo da Ponte"], nascita=1510,
                           periodo="Manierismo", movimento="Rinascimento veneziano"),
    "zuccari": dict(nome="Federico Zuccari", varianti=["Federico Zuccari", "Federico Zuccaro"], nascita=1539,
                    periodo="Manierismo", movimento="Manierismo"),
    # Barocco
    "annibale_carracci": dict(nome="Annibale Carracci", varianti=["Annibale Carracci"], nascita=1560,
                              periodo="Barocco", movimento="Classicismo bolognese"),
    "caravaggio": dict(nome="Caravaggio", varianti=["Michelangelo Merisi", "Caravaggio"], nascita=1571,
                       periodo="Barocco", movimento="Naturalismo caravaggesco"),
    "guido_reni": dict(nome="Guido Reni", varianti=["Guido Reni"], nascita=1575,
                       periodo="Barocco", movimento="Classicismo bolognese"),
    "guercino": dict(nome="Guercino", varianti=["Guercino", "Giovanni Francesco Barbieri"], nascita=1591,
                     periodo="Barocco", movimento="Barocco"),
    "pietro_da_cortona": dict(nome="Pietro da Cortona", varianti=["Pietro da Cortona"], nascita=1597,
                              periodo="Barocco", movimento="Barocco romano"),
    "bernini": dict(nome="Gian Lorenzo Bernini", varianti=["Gian Lorenzo Bernini", "Gianlorenzo Bernini"],
                    nascita=1598, periodo="Barocco", movimento="Barocco romano"),
    "domenichino": dict(nome="Domenichino", varianti=["Domenichino", "Domenico Zampieri"], nascita=1581,
                        periodo="Barocco", movimento="Classicismo bolognese"),
    "salvator_rosa": dict(nome="Salvator Rosa", varianti=["Salvator Rosa"], nascita=1615,
                          periodo="Barocco", movimento="Barocco"),
    "maratta": dict(nome="Carlo Maratta", varianti=["Carlo Maratta", "Carlo Maratti"], nascita=1625,
                    periodo="Barocco", movimento="Barocco romano"),
    "luca_giordano": dict(nome="Luca Giordano", varianti=["Luca Giordano"], nascita=1634,
                          periodo="Barocco", movimento="Barocco napoletano"),
    # Settecento
    "rosalba_carriera": dict(nome="Rosalba Carriera", varianti=["Rosalba Carriera"], nascita=1673,
                             periodo="Settecento", movimento="Rococò"),
    "tiepolo": dict(nome="Giambattista Tiepolo", varianti=["Giovanni Battista Tiepolo", "Giambattista Tiepolo"],
                    nascita=1696, periodo="Settecento", movimento="Rococò"),
    "canaletto": dict(nome="Canaletto", varianti=["Canaletto", "Giovanni Antonio Canal"], nascita=1697,
                      periodo="Settecento", movimento="Vedutismo"),
    "pietro_longhi": dict(nome="Pietro Longhi", varianti=["Pietro Longhi"], nascita=1702,
                          periodo="Settecento", movimento="Pittura di genere"),
    "guardi": dict(nome="Francesco Guardi", varianti=["Francesco Guardi"], nascita=1712,
                   periodo="Settecento", movimento="Vedutismo"),
    "piranesi": dict(nome="Giovanni Battista Piranesi", varianti=["Giovanni Battista Piranesi", "Piranesi"],
                     nascita=1720, periodo="Settecento", movimento="Vedutismo / incisione"),
    "panini": dict(nome="Giovanni Paolo Panini", varianti=["Giovanni Paolo Panini", "Giovanni Paolo Pannini"],
                   nascita=1691, periodo="Settecento", movimento="Vedutismo"),
    "batoni": dict(nome="Pompeo Batoni", varianti=["Pompeo Batoni"], nascita=1708,
                   periodo="Settecento", movimento="Ritratto / classicismo"),
    "bellotto": dict(nome="Bernardo Bellotto", varianti=["Bernardo Bellotto"], nascita=1722,
                     periodo="Settecento", movimento="Vedutismo"),
    # Neoclassicismo
    "appiani": dict(nome="Andrea Appiani", varianti=["Andrea Appiani"], nascita=1754,
                    periodo="Neoclassicismo", movimento="Neoclassicismo"),
    "canova": dict(nome="Antonio Canova", varianti=["Antonio Canova"], nascita=1757,
                   periodo="Neoclassicismo", movimento="Neoclassicismo"),
    # Ottocento
    "hayez": dict(nome="Francesco Hayez", varianti=["Francesco Hayez"], nascita=1791,
                  periodo="Ottocento", movimento="Romanticismo"),
    "segantini": dict(nome="Giovanni Segantini", varianti=["Giovanni Segantini"], nascita=1858,
                      periodo="Ottocento", movimento="Divisionismo"),
    "pellizza": dict(nome="Giuseppe Pellizza da Volpedo", varianti=["Pellizza da Volpedo"], nascita=1868,
                     periodo="Ottocento", movimento="Divisionismo"),
    # Novecento
    "balla": dict(nome="Giacomo Balla", varianti=["Giacomo Balla"], nascita=1871,
                  periodo="Novecento", movimento="Futurismo"),
    "modigliani": dict(nome="Amedeo Modigliani", varianti=["Amedeo Modigliani"], nascita=1884,
                       periodo="Novecento", movimento="Scuola di Parigi"),
    "de_chirico": dict(nome="Giorgio de Chirico", varianti=["Giorgio de Chirico"], nascita=1888,
                       periodo="Novecento", movimento="Pittura metafisica"),
}

PERIODS = ["Gotico / Proto-Rinascimento", "Primo Rinascimento", "Alto Rinascimento", "Manierismo",
           "Barocco", "Settecento", "Neoclassicismo", "Ottocento", "Novecento"]

# Nomi che contengono una variante ma indicano un'altra persona (trovati ispezionando le etichette
# degli agenti nei record raccolti): un'etichetta che li contiene non conferma l'artista.
FALSI_POSITIVI = {
    "raffaello": ["Sadeler", "Romanelli", "Mengs", "Schiaminossi", "Custos", "Morghen", "Tuck"],
    "caravaggio": ["Polidoro", "Gianni"],
    "michelangelo": ["Merisi", "Caravaggio", "Cerquozzi"],
    "correggio": ["Joseph"],
    "piranesi": ["Francesco", "Laura"],
    "canaletto": ["Bellotto", "Belotto"],
    "duccio": ["Agostino"],
    "giotto": ["Stoppino"],
    "tiziano": ["Mietto", "Aspetti"],
    "parmigianino": ["Rocca", "tânărul"],
    "tintoretto": ["Domenico"],
    "guardi": ["Andrea di Francesco"],
}
