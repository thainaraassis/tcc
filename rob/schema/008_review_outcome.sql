-- What each review assesses; it is sent to the model as the scope of every analysis.
-- Its own table, so that `review` keeps the shape older code inserts into.
CREATE TABLE review_outcome (
    review_id INTEGER PRIMARY KEY REFERENCES review(id),
    outcome   TEXT NOT NULL
);
