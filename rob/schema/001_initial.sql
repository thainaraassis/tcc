-- Initial schema. 

-- ---------------------------------------------------------------- access

CREATE TABLE review (
    id          INTEGER PRIMARY KEY,
    token       TEXT NOT NULL UNIQUE,   -- secrets.token_urlsafe(32); the URL is /r/{token}
    title       TEXT,
    created_at  TEXT NOT NULL
);

-- ---------------------------------------------------------------- articles

-- Content-addressed and global: the same PDF sent to two reviews is one row,
-- which is what makes extraction and cache reuse safe.
CREATE TABLE article (
    id            INTEGER PRIMARY KEY,
    file_sha256   TEXT NOT NULL UNIQUE,
    original_name TEXT,
    size_bytes    INTEGER,
    page_count    INTEGER,
    doi           TEXT,
    study_id      TEXT,                 
    created_at    TEXT NOT NULL
);

-- One extraction of one PDF. Judgement offsets are inside a document, never
-- inside an article, because two extractors give two different texts.
CREATE TABLE document (
    id                INTEGER PRIMARY KEY,
    article_id        INTEGER NOT NULL REFERENCES article(id),
    extractor         TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    text              TEXT NOT NULL,
    text_sha256       TEXT NOT NULL,
    char_count        INTEGER NOT NULL,
    page_offsets      TEXT NOT NULL,    -- JSON: [0, 3120, 6488, ...] start offset of each page
    warnings          TEXT,
    created_at        TEXT NOT NULL,
    UNIQUE (article_id, extractor, extractor_version)
);

-- An article's state within one review. document_id pins which extraction the
-- screen renders, so the highlight cannot land on the wrong text.
CREATE TABLE review_article (
    review_id    INTEGER NOT NULL REFERENCES review(id),
    article_id   INTEGER NOT NULL REFERENCES article(id),
    document_id  INTEGER REFERENCES document(id),
    run_id       INTEGER REFERENCES run(id),
    state        TEXT NOT NULL CHECK (
                     state IN ('queued','extracting','judging','ready','partial','failed')
                 ),
    error_code   TEXT,
    error_detail TEXT,
    opened_at    TEXT,                  
    added_at     TEXT NOT NULL,
    PRIMARY KEY (review_id, article_id)
);

CREATE TABLE passage (
    id          INTEGER PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES document(id),
    ordinal     INTEGER NOT NULL,
    start_char  INTEGER NOT NULL,
    end_char    INTEGER NOT NULL,
    page        INTEGER,
    text        TEXT NOT NULL
);

-- External-content FTS5: the text lives in passage, the index only points at
-- it. Kept in sync by the three triggers below.
CREATE VIRTUAL TABLE passage_fts USING fts5(
    text,
    content='passage',
    content_rowid='id',
    tokenize='porter unicode61'
);

CREATE TRIGGER passage_ai AFTER INSERT ON passage BEGIN
    INSERT INTO passage_fts(rowid, text) VALUES (new.id, new.text);
END;

CREATE TRIGGER passage_ad AFTER DELETE ON passage BEGIN
    INSERT INTO passage_fts(passage_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TRIGGER passage_au AFTER UPDATE ON passage BEGIN
    INSERT INTO passage_fts(passage_fts, rowid, text) VALUES ('delete', old.id, old.text);
    INSERT INTO passage_fts(rowid, text) VALUES (new.id, new.text);
END;

-- ---------------------------------------------------------------- runs

CREATE TABLE run (
    id                INTEGER PRIMARY KEY,
    kind              TEXT NOT NULL CHECK (kind IN ('platform', 'experiment')),
    label             TEXT,
    strategy          TEXT NOT NULL,
    model             TEXT NOT NULL,
    provider          TEXT NOT NULL,
    prompt_version    TEXT NOT NULL,
    prompt_sha256     TEXT NOT NULL,
    extractor         TEXT,
    extractor_version TEXT,
    corpus_version    TEXT,
    split             TEXT CHECK (split IN ('dev', 'test')),
    parameters        TEXT NOT NULL,    -- JSON: temperature, top_p, max_tokens, seed
    repetition        INTEGER NOT NULL DEFAULT 0,
    git_sha           TEXT,
    cost_cap_usd      REAL,
    -- Reserved at dispatch and released on completion, so that N calls in
    -- flight cannot each pass the cap and blow it together.
    reserved_cost_usd REAL NOT NULL DEFAULT 0,
    state             TEXT,
    started_at        TEXT,
    finished_at       TEXT,
    article_count     INTEGER,
    input_tokens      INTEGER,
    output_tokens     INTEGER,
    cost_usd          REAL
);

-- ---------------------------------------------------------------- judgement

-- The machine always emits one of the three RoB judgements and separately
-- declares whether it located evidence. The two are independent.
CREATE TABLE machine_judgement (
    id               INTEGER PRIMARY KEY,
    run_id           INTEGER NOT NULL REFERENCES run(id),
    document_id      INTEGER NOT NULL REFERENCES document(id),
    domain           TEXT NOT NULL CHECK (domain IN ('D1','D2','D3','D4','D5','D6','D7')),
    judgement        TEXT NOT NULL CHECK (judgement IN ('low', 'high', 'unclear')),
    justification    TEXT NOT NULL,
    quote            TEXT,
    evidence_located INTEGER NOT NULL CHECK (evidence_located IN (0, 1)),
    similarity       REAL,
    match            TEXT CHECK (match IN ('exact', 'approximate', 'absent')),
    start_char       INTEGER,
    end_char         INTEGER,
    page             INTEGER,
    partial_text     INTEGER NOT NULL DEFAULT 0 CHECK (partial_text IN (0, 1)),
    attempt          INTEGER NOT NULL DEFAULT 1,
    created_at       TEXT NOT NULL,
    UNIQUE (run_id, document_id, domain, attempt),
    -- EDD §8.3, invariant 3: a located quote has a well-formed span.
    CHECK (evidence_located = 0 OR (start_char IS NOT NULL AND end_char > start_char))
);

-- The human decision is a separate table, never a column on the machine's
-- judgement.
CREATE TABLE human_decision (
    id                   INTEGER PRIMARY KEY,
    review_id            INTEGER NOT NULL REFERENCES review(id),
    article_id           INTEGER NOT NULL REFERENCES article(id),
    domain               TEXT NOT NULL CHECK (domain IN ('D1','D2','D3','D4','D5','D6','D7')),
    machine_judgement_id INTEGER REFERENCES machine_judgement(id),
    human_judgement      TEXT CHECK (human_judgement IN ('low', 'high', 'unclear')),
    human_justification  TEXT,
    state                TEXT NOT NULL CHECK (state IN ('draft', 'confirmed', 'changed')),
    ms_to_decision       INTEGER,
    decided_at           TEXT,
    UNIQUE (review_id, article_id, domain)
);

-- ---------------------------------------------------------------- accounting

CREATE TABLE llm_call (
    id               INTEGER PRIMARY KEY,
    run_id           INTEGER REFERENCES run(id),
    document_id      INTEGER REFERENCES document(id),
    domains          TEXT,              -- JSON: the domains this call covered
    cache_key        TEXT NOT NULL,
    cache_hit        INTEGER NOT NULL CHECK (cache_hit IN (0, 1)),
    input_tokens     INTEGER,
    output_tokens    INTEGER,
    cost_usd         REAL,
    avoided_cost_usd REAL,
    cost_source      TEXT,
    latency_ms       INTEGER,
    attempt          INTEGER,
    error            TEXT,
    text_strategy    TEXT NOT NULL CHECK (text_strategy IN ('full', 'bm25_selection')),
    original_chars   INTEGER,
    sent_chars       INTEGER,
    sent_ranges      TEXT,              -- JSON: [[0,12000],[41000,49000]]
    passage_ids      TEXT,              -- JSON: provenance of the BM25 selection (RNF-31)
    created_at       TEXT NOT NULL
);

-- ---------------------------------------------------------------- queue

CREATE TABLE task (
    id          INTEGER PRIMARY KEY,
    kind        TEXT NOT NULL CHECK (kind IN ('extract', 'judge')),
    review_id   INTEGER REFERENCES review(id),
    article_id  INTEGER REFERENCES article(id),
    run_id      INTEGER REFERENCES run(id),
    domains     TEXT,
    state       TEXT NOT NULL CHECK (state IN ('pending','running','done','failed','cancelled')),
    priority    INTEGER NOT NULL DEFAULT 100,
    attempts    INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT NOT NULL,
    started_at  TEXT,
    finished_at TEXT,
    error       TEXT
);

-- ---------------------------------------------------------------- evaluation

CREATE TABLE reference_standard (
    study_id       TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    domain         TEXT NOT NULL CHECK (domain IN ('D1','D2','D3','D4','D5','D6','D7')),
    judgement      TEXT NOT NULL CHECK (judgement IN ('low', 'high', 'unclear')),
    PRIMARY KEY (study_id, corpus_version, domain)
);

CREATE TABLE corpus_split (
    study_id       TEXT NOT NULL,
    corpus_version TEXT NOT NULL,
    split          TEXT NOT NULL CHECK (split IN ('dev', 'test')),
    PRIMARY KEY (study_id, corpus_version)
);

CREATE TABLE domain_metric (
    domain      TEXT NOT NULL CHECK (domain IN ('D1','D2','D3','D4','D5','D6','D7')),
    run_id      INTEGER NOT NULL REFERENCES run(id),
    kappa       REAL,
    agreement   REAL,
    n           INTEGER,
    measured_at TEXT NOT NULL,
    PRIMARY KEY (domain, run_id)
);

CREATE TABLE run_metric (
    run_id             INTEGER PRIMARY KEY REFERENCES run(id),
    kappa              REAL,
    agreement          REAL,
    exact_quotes       REAL,
    approximate_quotes REAL,
    n                  INTEGER,
    measured_at        TEXT NOT NULL
);

-- Quote relevance, 100 sampled pairs with a blind second pass.
CREATE TABLE annotation (
    machine_judgement_id INTEGER NOT NULL REFERENCES machine_judgement(id),
    rater                TEXT NOT NULL,
    pass_number          INTEGER NOT NULL,
    relevant             INTEGER CHECK (relevant IN (0, 1)),
    created_at           TEXT NOT NULL,
    PRIMARY KEY (machine_judgement_id, rater, pass_number)
);

-- ---------------------------------------------------------------- config

CREATE TABLE configuration (
    id                INTEGER PRIMARY KEY CHECK (id = 1),
    strategy          TEXT,
    model             TEXT,
    provider          TEXT,
    prompt_version    TEXT,
    extractor         TEXT,
    extractor_version TEXT,
    displayed_run_id  INTEGER REFERENCES run(id)
);

-- ---------------------------------------------------------------- indexes

-- Six indexes, each paid for by a named query. review.token and
-- article.file_sha256 are already covered by their UNIQUE constraints.

-- The follow screen asks for counts by state every 3s.
CREATE INDEX review_article_by_state ON review_article(review_id, state);

-- The article screen reads exactly seven rows.
CREATE INDEX machine_judgement_lookup ON machine_judgement(run_id, document_id, domain);

-- The worker's hot loop: WHERE state='pending' ORDER BY priority, id LIMIT 1.
CREATE INDEX task_next ON task(state, priority, id);

-- Cost and token aggregation per run.
CREATE INDEX llm_call_by_run ON llm_call(run_id);

-- Passages are always read for one document, in order.
CREATE INDEX passage_by_document ON passage(document_id, ordinal);
