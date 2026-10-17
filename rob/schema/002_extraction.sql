-- Only explicitly enrolled MinerU tasks are eligible; legacy tasks stay untouched.
CREATE TABLE extraction_job (
    task_id INTEGER PRIMARY KEY REFERENCES task(id),
    extractor_version TEXT NOT NULL
);
CREATE TABLE extraction_artifact (
    document_id INTEGER PRIMARY KEY REFERENCES document(id),
    directory TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL
);
