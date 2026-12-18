from strictdoc.core.project_config import ProjectConfig


def create_config() -> ProjectConfig:
    return ProjectConfig(
        project_title="RLICOT Requirements",
        dir_for_sdoc_cache=".strictdoc_cache",
        project_features=["ALL_FEATURES"],
        include_doc_paths=["/reqs/**"],
        exclude_doc_paths=["/docs/**"],
        include_source_paths=["/src/**"],
    )
