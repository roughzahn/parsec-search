# parsec-search

AI-powered semantic music search service used by `parsec-media-gateway`.

## Responsibilities

- Search API: `POST /search`
- Internal embedding ingestion: `POST /internal/v1/embeddings` (Bearer token)
- Internal metadata catalog: `POST /internal/v1/library/metadata` and `/delete` (Bearer token)
- Internal metadata lookup: `POST /internal/v1/library/metadata/search` (Bearer token)
- Readiness endpoint: `GET /health`
- Natural-language query embeddings with LAION-CLAP and cosine-similarity ranking.
- Command-line index builder and search implementation in `search-cli.py`.

## API

`POST /search` accepts JSON:

~~~json
{"query":"dark electronic music with heavy bass"}
~~~

The response remains compatible with the gateway integration:

~~~json
{
  "query": "dark electronic music with heavy bass",
  "seconds": 0.42,
  "results": [
    {"rank": 1, "score": 0.71, "path": "Artist/Album/track.flac"}
  ]
}
~~~

## Runtime data and Docker volumes

The repository contains application code and deployment configuration only. Runtime data is stored on the Docker host and mounted into the container:

| Container path | Purpose | Windows development default | Linux/vServer example |
|---|---|---|---|
| `/data` | `embeddings.db` (SQLite; legacy NPZ imported once) | `C:\parsec\search-data` | `/opt/parsec-search/data` |
| `/models` | CLAP checkpoint and Hugging Face cache | `C:\parsec\models` | `/opt/parsec-search/models` |

The server stores each normalized 512-dimensional embedding in `/data/embeddings.db` and loads an immutable NumPy matrix into memory for fast cosine search. The database is the durable source of truth; the in-memory matrix is refreshed after ingestion. On the first start only, an existing `/data/embedding-index.npz` is imported automatically. The CLAP checkpoint is loaded from `/models/630k-audioset-best.pt`. Data and model directories can be overridden with `PARSEC_SEARCH_DATA_DIR` and `PARSEC_SEARCH_MODEL_DIR` inside the container.

The host directories are configured through `PARSEC_SEARCH_DATA_PATH` and `PARSEC_SEARCH_MODEL_PATH`. Windows development uses the defaults in `compose.yaml`. The repository `.env.example` and standalone Compose file are for local development only; keep the local `.env` out of Git. Production is deployed exclusively through the `parsec-media-gateway` repository: its versioned production Compose configuration defines the Search data/model paths and embedding model/version, while the shared `PARSEC_SEARCH_INTERNAL_TOKEN` is stored once as a GitHub Environment Secret in the Gateway repository and injected into both the Gateway and Search containers. This repository does not need its own GitHub `prod` Environment or a duplicate production token.

Replacing the Docker image or container does not modify either host directory. The SQLite database therefore survives code changes, image rebuilds, container removal and recreation. SQLite uses WAL mode. Back up the database with SQLite backup tooling rather than copying only the main `.db` file while the service is running.

## GPU and CPU deployment

The base `compose.yaml` does not request a GPU and is suitable for a CPU-only host such as the vServer:

~~~bash
docker compose up -d --build
~~~

Windows development starts the GPU-enabled variant through:

~~~powershell
.\\start-parsec-search.cmd
~~~

This adds `compose.gpu.yaml`, which requests all available GPUs. Both variants use the same image, application code, API and persistent data layout. PyTorch selects CUDA when available and otherwise uses the CPU.

Stop the Windows development deployment:

~~~powershell
.\\stop-parsec-search.cmd
~~~

## Embedding ingestion

`POST /internal/v1/embeddings` is an internal, authenticated endpoint. It accepts the completed worker result (model ID, embedding version, 512 float values and source audio metadata) with `Authorization: Bearer <PARSEC_SEARCH_INTERNAL_TOKEN>`. The endpoint validates the model/version, vector dimensions, finite values and relative source path, then performs an idempotent upsert keyed by music path. The stored vector is normalized before persistence. A successful write returns HTTP 202. The active in-memory matrix is refreshed lazily on the next search request, so a batch of worker completions does not rebuild it once per track.

## Similar-track lookup

`POST /internal/v1/similar` finds the nearest tracks to an already indexed source track using its stored audio embedding. It is protected by the same `PARSEC_SEARCH_INTERNAL_TOKEN` bearer authentication as embedding ingestion and is intended for internal Gateway use only.

Request:

~~~json
{"path":"Artist/Album/source.flac","limit":10}
~~~

The relative path must exactly match an indexed library path. The optional limit defaults to 10 and is restricted to 1–50. The source track is excluded from results; ties are resolved by relative path for deterministic ordering. An unknown or unindexed source returns HTTP 404, invalid input returns HTTP 400, and the response contains rank, cosine similarity score and relative path. No new model or reindex is required.

This endpoint returns paths only. It does not provide title, artist or album metadata; those fields are not yet part of the Audio Node inventory or Search embedding schema.

## Embedding deletion

POST /internal/v1/embeddings/delete is an internal, authenticated endpoint. It accepts a relative music path and the size/modification timestamp of the source revision:

~~~json
{"path":"Artist/Album/track.flac","expectedSizeBytes":12345,"expectedLastModifiedUtc":"2026-11-09T12:00:00Z"}
~~~

Search removes the embedding only if it still represents that source revision (or if it came from the legacy NPZ import and has no revision metadata). This prevents a delayed deletion from removing a newer version of a track. The in-memory search snapshot is refreshed on the next query. Repeated deletion requests are safe.
## Embedded library metadata

Gateway synchronizes real embedded tags independently from CLAP embeddings. Search stores them in the same durable SQLite database but in a separate `library_metadata` table, so metadata updates never require an embedding job and embedding deletion does not remove metadata.

The internal endpoints use `Authorization: Bearer <PARSEC_SEARCH_INTERNAL_TOKEN>`:

- `POST /internal/v1/library/metadata` — idempotent upsert keyed by normalized relative path.
- `POST /internal/v1/library/metadata/delete` — idempotent delete by relative path.
- `POST /internal/v1/library/metadata/search` — exact and token-prefix lookup across title, artist, album, album artist and genre.
- `POST /internal/v1/library/metadata/search-track` — fuzzy lookup for an explicit artist/title pair using Jaro-Winkler, unrestricted Damerau-Levenshtein and order-independent title token similarity.

Track lookup accepts a structured artist/title pair and returns only candidates that pass independent artist and title thresholds (0.82 each, 0.86 combined). The combined score weights artist similarity at 60% and title similarity at 40%; ties are resolved by relative path. If the two best distinct artist/title pairs score within 0.03 of each other, the response sets ambiguous=true so the Gateway can ask the user instead of starting playback. Duplicate files with the same normalized artist/title tags are not treated as ambiguous. The endpoint is internal and uses the same bearer token.

~~~json
{"artist":"Designer","title":"Panda","limit":20}
~~~

This can resolve speech-recognition variants such as Designer to the catalog artist Desiigner, while refusing a candidate if either the artist or title is too dissimilar. The fuzzy lookup reads embedded tags only; it does not infer metadata from filenames or CLAP embeddings.

Metadata upsert example:

~~~json
{
  "path": "Artist/Album/track.flac",
  "title": "Track title",
  "artist": "Artist",
  "album": "Album",
  "albumArtist": "Artist",
  "genre": "Electronic",
  "year": 2025,
  "trackNumber": 1,
  "discNumber": 1,
  "durationSeconds": 212.5,
  "metadataHash": "sha256-of-embedded-tags"
}
~~~

All tag fields are nullable. Search preserves null values and never derives tags from paths, filenames, embeddings or semantic similarity. Metadata lookup accepts `{"query":"pink floyd","limit":10}`; it returns deterministic results with exact matches first, then token-prefix matches anywhere in tag fields. SQLite FTS5 indexes the tag text with Unicode-aware tokenization and diacritic normalization. Metadata upserts and deletes are independent of embedding rows and are safe to retry.

## Legacy index migration

The old NPZ file is supported as a one-time migration source only. A newly initialized, empty database imports it automatically. Uploading a replacement NPZ does not overwrite an existing database. To deliberately rebuild from a new legacy NPZ, stop the service, make a verified backup of `embeddings.db`, remove the database and its `-wal`/`-shm` companions, replace the NPZ, then start the service to trigger the one-time import. Do not do this for normal worker updates; use the ingestion API instead.

The SQLite database is not stored in the image or in the Git repository. No database backup is maintained by this service. The old NPZ file is retained as a migration source and is imported only when a new, empty database is initialized.

## Endpoints

- Container endpoint for the gateway: `http://parsec-search:8000`
- Local API endpoint (loopback only): `http://127.0.0.1:8765`
- Container port: `8000`
- Host port: `8765` (bound to loopback only)

## CLI index builder

`search-cli.py` can rebuild the cached vector index from the worker's CSV and individual embedding files. Its paths are configurable with:

- `PARSEC_SEARCH_SOURCE_INDEX` (default `/data/clap-index.csv`)
- `PARSEC_SEARCH_EMBEDDINGS_DIR` (default `/embeddings`)
- `PARSEC_SEARCH_DATA_DIR` (output directory for `embedding-index.npz`)
- `PARSEC_SEARCH_MODEL_DIR` (CLAP checkpoint directory)

This remains a legacy offline tool. Its NPZ output is imported only into a new, empty SQLite database; it does not update an existing live database.
## Quality checks and releases

Pull requests run the GitHub Actions workflow in `.github/workflows/ci.yml`. It validates the Docker build definition, compiles the Python application, runs unit tests without downloading the CLAP model, and builds the complete Docker image.

Stable releases are created manually from the GitHub Actions tab using `Release`. Choose `major`, `minor` or `patch`; the workflow calculates the next semantic version and publishes an immutable version tag to GHCR. Deployments must pin the exact version; no mutable `latest` or `stable` tag is published.

The Search service is API-only. It does not serve a browser UI; the separate `parsec-admin-tool` project provides the human-facing interface. `GET /` returns 404 while `/search` and `/health` remain available.
