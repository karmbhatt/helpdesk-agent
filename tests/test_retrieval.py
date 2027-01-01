from app.config import settings
from app.retrieval import load_chunks, reciprocal_rank_fusion


def test_chunks_are_unique_and_keep_their_heading():
    chunks = load_chunks(settings.kb_dir)
    assert len({c["id"] for c in chunks}) == len(chunks)
    vpn = next(c for c in chunks if c["id"] == "vpn.md#Setup")
    assert vpn["text"].startswith("VPN and remote access > Setup")


def test_rrf_prefers_items_both_lists_agree_on():
    assert reciprocal_rank_fusion([["a", "b"], ["c", "b"]])[0] == "b"
