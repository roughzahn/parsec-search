import os
import tempfile
import unittest

import numpy as np

from embedding_store import EmbeddingStore

MODEL_ID = "laion-clap-630k-audioset-v1"


def make_result(path="Artist/Album/track.flac", vector=None, size=12345):
    values = np.ones(512, dtype=np.float32) if vector is None else np.asarray(vector, dtype=np.float32)
    return {
        "modelId": MODEL_ID,
        "embeddingVersion": 1,
        "dimensions": 512,
        "embedding": values.tolist(),
        "audio": {
            "path": path,
            "sizeBytes": size,
            "lastModifiedUtc": "2026-11-09T12:00:00Z",
            "contentHash": "sha256:abc",
        },
    }


class EmbeddingStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = os.path.join(self.temp.name, "embeddings.db")
        self.store = EmbeddingStore(self.database)
        self.store.initialize(MODEL_ID, 1)

    def tearDown(self):
        self.temp.cleanup()

    def test_upsert_persists_and_refreshes_snapshot(self):
        self.store.upsert(make_result(), MODEL_ID, 1)
        vectors, paths = self.store.snapshot(MODEL_ID, 1)
        self.assertEqual(paths, ["Artist/Album/track.flac"])
        self.assertEqual(vectors.shape, (1, 512))
        self.assertAlmostEqual(float(np.linalg.norm(vectors[0])), 1.0, places=5)

        restarted = EmbeddingStore(self.database)
        restarted.initialize(MODEL_ID, 1)
        vectors_after_restart, paths_after_restart = restarted.snapshot(MODEL_ID, 1)
        self.assertEqual(paths_after_restart, paths)
        np.testing.assert_allclose(vectors_after_restart, vectors)

    def test_repeated_ingestion_is_idempotent_by_path(self):
        self.store.upsert(make_result(vector=np.ones(512)), MODEL_ID, 1)
        self.store.upsert(make_result(vector=np.full(512, 2.0), size=54321), MODEL_ID, 1)
        self.assertEqual(self.store.count(MODEL_ID, 1), 1)
        vectors, _ = self.store.snapshot(MODEL_ID, 1)
        np.testing.assert_allclose(vectors[0], np.full(512, 1 / np.sqrt(512)), rtol=1e-5)

    def test_delete_removes_matching_revision_and_refreshes_snapshot(self):
        self.store.upsert(make_result(), MODEL_ID, 1)
        result = self.store.delete(
            "Artist/Album/track.flac", 12345, "2026-11-09T12:00:00Z"
        )
        self.assertTrue(result["deleted"])
        vectors, paths = self.store.snapshot(MODEL_ID, 1)
        self.assertEqual(paths, [])
        self.assertEqual(vectors.shape, (0, 512))

    def test_delete_does_not_remove_a_newer_revision(self):
        self.store.upsert(make_result(size=54321), MODEL_ID, 1)
        result = self.store.delete(
            "Artist/Album/track.flac", 12345, "2026-11-09T12:00:00Z"
        )
        self.assertFalse(result["deleted"])
        self.assertEqual(self.store.count(MODEL_ID, 1), 1)

    def test_delete_can_remove_legacy_embedding_without_revision_metadata(self):
        with self.store._connect() as connection:
            connection.execute("""
                INSERT INTO embeddings(path, model_id, embedding_version, dimensions, vector, updated_at)
                VALUES(?, ?, 1, 512, ?, ?)
            """, ("Legacy/track.flac", MODEL_ID, np.ones(512, dtype=np.float32).tobytes(), "now"))
        result = self.store.delete("Legacy/track.flac", 100, "2026-11-09T12:00:00Z")
        self.assertTrue(result["deleted"])
        self.assertEqual(self.store.count(MODEL_ID, 1), 0)

    def test_similar_returns_other_tracks_from_persisted_vectors(self):
        source = np.zeros(512, dtype=np.float32)
        source[0] = 1.0
        close = np.zeros(512, dtype=np.float32)
        close[0] = 0.9
        close[1] = 0.1
        far = np.zeros(512, dtype=np.float32)
        far[1] = 1.0
        self.store.upsert(make_result(path="A/source.flac", vector=source), MODEL_ID, 1)
        self.store.upsert(make_result(path="B/close.flac", vector=close), MODEL_ID, 1)
        self.store.upsert(make_result(path="C/far.flac", vector=far), MODEL_ID, 1)

        result = self.store.similar("A/source.flac", MODEL_ID, 1, 5)

        self.assertEqual([self.store.snapshot(MODEL_ID, 1)[1][index] for index, _ in result],
                         ["B/close.flac", "C/far.flac"])

    def test_similar_rejects_unknown_source_and_path_traversal(self):
        with self.assertRaises(KeyError):
            self.store.similar("missing.flac", MODEL_ID, 1)
        with self.assertRaisesRegex(ValueError, "escape"):
            self.store.similar("../outside.flac", MODEL_ID, 1)

    def test_rejects_wrong_model_and_invalid_vector(self):
        payload = make_result()
        payload["modelId"] = "other-model"
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            self.store.upsert(payload, MODEL_ID, 1)

        payload = make_result()
        payload["embedding"] = [0.1, 0.2]
        payload["dimensions"] = 2
        with self.assertRaisesRegex(ValueError, "512"):
            self.store.upsert(payload, MODEL_ID, 1)

    def test_rejects_path_traversal(self):
        with self.assertRaisesRegex(ValueError, "escape"):
            self.store.upsert(make_result(path="../outside.flac"), MODEL_ID, 1)

    def test_imports_legacy_npz_once(self):
        legacy_path = os.path.join(self.temp.name, "embedding-index.npz")
        np.savez_compressed(
            legacy_path,
            vectors=np.ones((2, 512), dtype=np.float32),
            paths=np.asarray(["A/one.flac", "B/two.flac"]),
            ids=np.asarray(["one", "two"]),
        )
        database = os.path.join(self.temp.name, "legacy.db")
        migrated = EmbeddingStore(database, legacy_path)
        migrated.initialize(MODEL_ID, 1)
        self.assertEqual(migrated.count(MODEL_ID, 1), 2)
        vectors, paths = migrated.snapshot(MODEL_ID, 1)
        self.assertEqual(paths, ["A/one.flac", "B/two.flac"])
        self.assertEqual(vectors.shape, (2, 512))


    def test_metadata_upsert_is_durable_and_independent_from_embeddings(self):
        payload = {
            "path": "Artist/Album/song.flac",
            "title": "Blue Train",
            "artist": "John Coltrane",
            "album": "Blue Train",
            "albumArtist": "John Coltrane",
            "genre": "Jazz",
            "year": 1957,
            "trackNumber": 1,
            "discNumber": 1,
            "durationSeconds": 640.5,
            "metadataHash": "tag-sha256",
        }
        self.store.upsert(make_result(), MODEL_ID, 1)
        result = self.store.upsert_metadata(payload)
        self.assertEqual(result["path"], payload["path"])
        self.assertEqual(self.store.metadata_count(), 1)
        self.assertEqual(self.store.count(MODEL_ID, 1), 1)

        restarted = EmbeddingStore(self.database)
        restarted.initialize(MODEL_ID, 1)
        matches = restarted.search_metadata("Blue Train")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["title"], "Blue Train")
        self.assertEqual(matches[0]["artist"], "John Coltrane")
        self.assertEqual(matches[0]["year"], 1957)
        self.assertEqual(restarted.count(MODEL_ID, 1), 1)

    def test_metadata_search_supports_unicode_casefold_and_prefix_matching(self):
        self.store.upsert_metadata({
            "path": "Björk/Post/01.flac",
            "title": "Jóga",
            "artist": "Björk",
            "album": "Post",
            "albumArtist": "Björk",
            "genre": "Electronic",
            "year": 1995,
            "trackNumber": 1,
            "discNumber": 1,
            "durationSeconds": 300.0,
            "metadataHash": "unicode-tags",
        })
        matches = self.store.search_metadata("björ")
        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["artist"], "Björk")
        self.store.upsert_metadata({
            "path": "Jazz/Blue Train/01.flac",
            "title": "Blue Train",
            "artist": "John Coltrane",
            "album": "Blue Train",
        })
        self.assertEqual(self.store.search_metadata("JÓG")[0]["title"], "Jóga")
        self.assertEqual(self.store.search_metadata("Coltrane")[0]["artist"], "John Coltrane")

    def test_metadata_search_prioritizes_exact_matches_and_is_deterministic(self):
        self.store.upsert_metadata({
            "path": "B/Album/track.flac", "title": "Blue", "artist": "Artist B"
        })
        self.store.upsert_metadata({
            "path": "A/Album/track.flac", "title": "Blue Train", "artist": "Artist A"
        })
        matches = self.store.search_metadata("Blue")
        self.assertEqual([item["path"] for item in matches],
                         ["B/Album/track.flac", "A/Album/track.flac"])

    def test_metadata_upsert_preserves_null_tag_values(self):
        self.store.upsert_metadata({"path": "Unknown/track.flac"})
        match = self.store.search_metadata("Unknown")
        self.assertEqual(match, [])
        self.assertEqual(self.store.metadata_count(), 1)
        with self.store._connect() as connection:
            row = connection.execute(
                "SELECT title, artist, year, metadata_hash FROM library_metadata WHERE path=?",
                ("Unknown/track.flac",),
            ).fetchone()
        self.assertEqual(row, (None, None, None, None))

    def test_metadata_upsert_is_idempotent_by_path_and_replaces_values(self):
        self.store.upsert_metadata({"path": "Artist/Album/track.flac", "title": "Old"})
        self.store.upsert_metadata({"path": "Artist/Album/track.flac", "title": "New"})
        self.assertEqual(self.store.metadata_count(), 1)
        self.assertEqual(self.store.search_metadata("New")[0]["title"], "New")
        self.assertEqual(self.store.search_metadata("Old"), [])

    def test_metadata_delete_is_idempotent_and_does_not_delete_embedding(self):
        self.store.upsert(make_result(), MODEL_ID, 1)
        self.store.upsert_metadata({"path": "Artist/Album/track.flac", "title": "Track"})
        first = self.store.delete_metadata("Artist/Album/track.flac")
        second = self.store.delete_metadata("Artist/Album/track.flac")
        self.assertTrue(first["deleted"])
        self.assertFalse(second["deleted"])
        self.assertEqual(self.store.metadata_count(), 0)
        self.assertEqual(self.store.count(MODEL_ID, 1), 1)

    def test_metadata_delete_normalizes_windows_separators(self):
        self.store.upsert_metadata({"path": r"Artist\Album\track.flac", "title": "Track"})
        result = self.store.delete_metadata("Artist/Album/track.flac")
        self.assertTrue(result["deleted"])

    def test_metadata_validation_rejects_path_traversal_and_invalid_values(self):
        for path in ("../outside.flac", "/outside.flac", "C:/outside.flac", "Artist//track.flac"):
            with self.subTest(path=path):
                with self.assertRaises(ValueError):
                    self.store.upsert_metadata({"path": path})
        with self.assertRaisesRegex(ValueError, "year"):
            self.store.upsert_metadata({"path": "Artist/track.flac", "year": -1})
        with self.assertRaisesRegex(ValueError, "durationSeconds"):
            self.store.upsert_metadata({"path": "Artist/track.flac", "durationSeconds": float("nan")})
        with self.assertRaisesRegex(ValueError, "title"):
            self.store.upsert_metadata({"path": "Artist/track.flac", "title": 123})

    def test_metadata_lookup_by_paths_returns_semantic_matches_in_requested_order(self):
        self.store.upsert_metadata({
            "path": "Artist/One/track.flac", "title": "Pop Song", "artist": "Artist One"
        })
        self.store.upsert_metadata({
            "path": "Artist/Two/track.flac", "title": "Jazz Song", "artist": "Artist Two"
        })

        matches = self.store.get_metadata_by_paths([
            "Artist/Two/track.flac", "Missing/track.flac", r"Artist\One\track.flac"
        ])

        self.assertEqual([item["path"] for item in matches], [
            "Artist/Two/track.flac", "Artist/One/track.flac"
        ])
        self.assertEqual(matches[0]["title"], "Jazz Song")
        self.assertEqual(matches[1]["artist"], "Artist One")

    def test_metadata_lookup_by_paths_validates_input(self):
        for paths in (None, [], ["../outside.flac"], ["Artist/track.flac"] * 51):
            with self.subTest(paths=paths):
                with self.assertRaises(ValueError):
                    self.store.get_metadata_by_paths(paths)

    def test_metadata_search_validates_query_and_limit(self):
        with self.assertRaises(ValueError):
            self.store.search_metadata("")
        with self.assertRaises(ValueError):
            self.store.search_metadata("track", 0)
        with self.assertRaises(ValueError):
            self.store.search_metadata("track", 51)

    def test_fuzzy_track_search_finds_designer_as_desiiigner_and_panda(self):
        self.store.upsert_metadata({
            "path": "Desiigner/New English/01.flac",
            "title": "Panda",
            "artist": "Desiigner",
            "album": "New English",
        })
        self.store.upsert_metadata({
            "path": "Other Artist/Panda/01.flac",
            "title": "Panda",
            "artist": "Other Artist",
        })
        matches = self.store.search_track_metadata("Designer", "Panda")
        self.assertEqual([item["path"] for item in matches["results"]], ["Desiigner/New English/01.flac"])
        self.assertFalse(matches["ambiguous"])

    def test_fuzzy_track_search_supports_exact_names_and_deterministic_ranking(self):
        self.store.upsert_metadata({
            "path": "Artist B/Album/track.flac", "title": "Panda", "artist": "Desiigner"
        })
        self.store.upsert_metadata({
            "path": "Artist A/Album/track.flac", "title": "Panda", "artist": "Desiigner"
        })
        matches = self.store.search_track_metadata("Desiigner", "Panda")
        self.assertEqual([item["path"] for item in matches["results"]], [
            "Artist A/Album/track.flac", "Artist B/Album/track.flac"
        ])
        self.assertFalse(matches["ambiguous"])

    def test_fuzzy_track_search_uses_album_artist_when_track_artist_is_missing(self):
        self.store.upsert_metadata({
            "path": "Artist/Album/track.flac",
            "title": "Panda",
            "albumArtist": "Desiigner",
        })
        matches = self.store.search_track_metadata("Designer", "Panda")
        self.assertEqual(len(matches["results"]), 1)
        self.assertEqual(matches["results"][0]["albumArtist"], "Desiigner")
        self.assertFalse(matches["ambiguous"])

    def test_fuzzy_track_search_marks_close_distinct_candidates_as_ambiguous(self):
        self.store.upsert_metadata({
            "path": "Designer/Album/Panda.flac", "title": "Panda", "artist": "Designer"
        })
        self.store.upsert_metadata({
            "path": "Desiigner/Album/Panda.flac", "title": "Panda", "artist": "Desiigner"
        })
        matches = self.store.search_track_metadata("Designr", "Panda")
        self.assertEqual(len(matches["results"]), 2)
        self.assertTrue(matches["ambiguous"])

    def test_fuzzy_track_search_validates_artist_title_and_limit(self):
        for artist, title, limit in (("", "Panda", 10), ("Desiigner", "", 10),
                                     ("Desiigner", "Panda", 0), ("Desiigner", "Panda", 51)):
            with self.subTest(artist=artist, title=title, limit=limit):
                with self.assertRaises(ValueError):
                    self.store.search_track_metadata(artist, title, limit)


if __name__ == "__main__":
    unittest.main()
