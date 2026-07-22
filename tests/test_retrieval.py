from app.policy.retrieval import PolicyRetriever, build_retrieval_query


def test_chunking_finds_all_expected_policy_sections():
    retriever = PolicyRetriever()
    ids = retriever.all_chunk_ids()
    assert ids == {"PD-1", "PD-2", "PD-3", "PD-4", "PD-5", "PD-6"}


def test_retrieve_ranks_relevant_chunk_first():
    retriever = PolicyRetriever()
    results = retriever.retrieve("blocked vendor never book any price", k=1)
    assert results[0].chunk_id == "PD-5"


def test_retrieve_respects_top_k():
    retriever = PolicyRetriever()
    assert len(retriever.retrieve("policy", k=2)) == 2
    assert len(retriever.retrieve("policy", k=6)) == 6


def test_situation_hints_change_query_and_ranking():
    retriever = PolicyRetriever()
    plain_query = build_retrieval_query(disruption_reason="mechanical issue", segment_types=["flight"], tier="senior")
    hinted_query = build_retrieval_query(
        disruption_reason="mechanical issue", segment_types=["flight"], tier="senior",
        situation_hints=["time saving fare exception threshold manager notification"],
    )
    assert plain_query != hinted_query
    top_hinted = retriever.retrieve(hinted_query, k=1)[0]
    assert top_hinted.chunk_id == "PD-3"
