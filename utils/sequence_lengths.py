"""Default history and forecast lengths for the benchmark datasets."""


def get_sequence_lengths(dataset):
    name = str(dataset).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    name = name.upper().replace("-", "")
    if name in {"METRLA", "PEMSBAY", "PEMS03", "PEMS04", "PEMS07", "PEMS08", "PEMSD4", "PEMSD8"}:
        return 12, 12
    if name.startswith("KNOWAIR"):
        return 96, 12
    return 96, 336
