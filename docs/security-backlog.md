# Security backlog

Things found but deliberately deferred. Each entry says why it is safe to wait.

- **Orphan chunks (Milestone 1).** If a page is removed from `corpus/`, its old documents
  and chunks stay in the database. The corpus is frozen, so this cannot happen in normal use.
- **Filtered vector search recall (Milestone 1).** The vector index filters by chunk set
  after the nearest-neighbour search, so a query can return fewer than `top_k` rows when
  many chunk sets exist. With about 21 pages this is small. Revisit when comparing chunk sets.
- **Concurrent ingest (Milestone 1).** Two ingests of the same chunk set at the same time
  may fail with a unique violation. The transaction rolls back, so no bad data is written.
