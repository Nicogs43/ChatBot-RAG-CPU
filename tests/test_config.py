from pathlib import Path

import config


def test_paths_are_absolute_and_inside_the_repo():
    assert config.ROOT.is_absolute()
    assert (config.ROOT / "bin" / "config.py").exists()
    for path in (config.vectorstore_path, config.pdf_path, config.reranker_path):
        assert Path(path).is_absolute()
        assert config.ROOT in Path(path).parents


def test_every_model_has_a_path_under_model_dir_and_a_system_prompt():
    for key, details in config.model_dict.items():
        assert config.ROOT / "model" in Path(details["model_path"]).parents, key
        assert details["system_prompt"].strip(), key


def test_default_model_is_a_known_key():
    assert config.default_model in config.model_dict


def test_user_prompt_template_has_question_and_context():
    text = config.USER_PROMPT_TEMPLATE.format(input="Q?", context="C.")
    assert "Q?" in text and "C." in text


def test_rerank_keeps_no_more_than_search_returns():
    assert config.retrieval_config["vector_rerank_top_n"] <= config.retrieval_config["vector_search_top_k"]


def test_model_label_shows_name_and_variant():
    assert config.model_label("qwen_0.5b") == "Qwen2.5-0.5B-Instruct"
    assert config.model_label("phi_int4") == "Phi-3.5-mini-instruct (int4)"


def test_available_models_lists_only_exports_on_disk(tmp_path, monkeypatch):
    present = tmp_path / "present"
    present.mkdir()
    (present / "openvino_model.xml").write_text("<net/>")
    monkeypatch.setattr(
        config,
        "model_dict",
        {
            "here": {"model_path": str(present), "system_prompt": "x"},
            "missing": {"model_path": str(tmp_path / "missing"), "system_prompt": "x"},
        },
    )
    assert config.available_models() == ["here"]


def test_available_models_includes_vision_language_exports(tmp_path, monkeypatch):
    # Multimodal exports such as Qwen3.5 have openvino_language_model.xml instead of openvino_model.xml.
    vlm = tmp_path / "vlm"
    vlm.mkdir()
    (vlm / "openvino_language_model.xml").write_text("<net/>")
    monkeypatch.setattr(config, "model_dict", {"vlm": {"model_path": str(vlm), "system_prompt": "x"}})
    assert config.available_models() == ["vlm"]


def test_qwen3_5_label_shows_precision():
    assert config.model_label("qwen3.5_0.8b") == "Qwen3.5-0.8B (fp16)"


def test_baseline_profile_matches_the_thesis_settings():
    baseline = config.retrieval_profiles["baseline"]
    assert baseline["vectorstore_path"] == str(config.ROOT / "vectorstore_ov_400_50")
    assert baseline["embedding_model_id"] == "BAAI/bge-small-en-v1.5"
    assert baseline["query_instruction"] is None
    assert baseline["hybrid"] is False
    expected = dict(
        search_method="similarity_score_threshold", vector_search_top_k=5, vector_rerank_top_n=2, score_threshold=0.6
    )
    assert {key: baseline[key] for key in expected} == expected
    assert config.retrieval_config == expected


def test_default_profile_is_hybrid_m3():
    assert config.default_retrieval_profile == "hybrid_m3"


def test_every_profile_has_index_and_embedder():
    for name, profile in config.retrieval_profiles.items():
        for key in ("vectorstore_path", "embedding_model_id", "hybrid"):
            assert key in profile, (name, key)


def test_hybrid_profile_uses_bge_m3_without_query_instruction():
    hybrid = config.retrieval_profiles["hybrid_m3"]
    assert hybrid["embedding_model_id"] == "BAAI/bge-m3"
    assert hybrid["query_instruction"] == ""
    assert hybrid["hybrid"] is True


def test_installed_paths_live_under_the_data_root(installed_config, tmp_path):
    assert installed_config.DATA_ROOT == tmp_path
    assert installed_config.INSTALLED
    assert Path(installed_config.pdf_path) == tmp_path / "documents" / "Ports_chapters_10_to_20.pdf"
    assert Path(installed_config.reranker_path) == tmp_path / "reranker" / "bge-reranker-v2-m3_quantized"
    assert installed_config.embedding_models_dir == tmp_path / "models"
    for profile in installed_config.retrieval_profiles.values():
        assert tmp_path in Path(profile["vectorstore_path"]).parents
    for details in installed_config.model_dict.values():
        assert (tmp_path / "model") in Path(details["model_path"]).parents
    assert installed_config.CACHE_DIR == tmp_path / "cache"
    assert installed_config.ENV_PATH == tmp_path / ".env"
    assert installed_config.DATA_DIR == installed_config.ROOT / "data"  # results stay with the code


def test_without_data_root_everything_stays_in_the_repo():
    assert not config.INSTALLED
    assert config.DATA_ROOT == config.ROOT
    assert Path(config.pdf_path) == config.ROOT / "samples" / "Ports_chapters_10_to_20.pdf"


def test_model_label_works_with_a_data_root(installed_config):
    assert installed_config.model_label("phi_int4") == "Phi-3.5-mini-instruct (int4)"


def test_installed_config_restores_the_shared_objects_afterwards(installed_config):
    assert installed_config.INSTALLED  # the next test checks what the fixture leaves behind


def test_modules_still_share_configs_objects_after_a_reload():
    import retrieval

    assert retrieval.retrieval_profiles is config.retrieval_profiles
