from src.pipeline import build_artifacts


if __name__ == "__main__":
    manifest = build_artifacts(force_rebuild=True)
    print(manifest)

