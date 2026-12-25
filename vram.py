"""Video memory guard for models that share the discrete GPU with the large model."""
from ingest import InputError


# GB taken on the card by one instance, rounded up from measurements on the Arc Pro B70.
NEED = dict(doc=1.0, query_embedding=1.0, rerank=1.5, asr=2.0, det=1.0, rec=.3,
            siglip=1.0, siglip_int8=1.0, whisper=2.0, vl_embedding=2.2, vl_rerank=2.2)
RESERVE = .5  # Left free so that running models can still allocate work buffers.


def small(key, memory):
    """Refuse a small model that does not fit next to what already runs."""
    if memory is None:
        raise InputError("读不到 B70 显存，未启动 / B70 memory unavailable")
    free = memory[1]-memory[0]
    if free < NEED[key]+RESERVE:
        raise InputError(f"B70 显存不足：剩余 {free:.1f} GB，此模型约需 {NEED[key]:.1f} GB。"
                         "请先停止 B70 上的其他模型 / Not enough video memory")


def large(ratio, memory):
    """vLLM takes a fixed share of the card; the small models must leave that much free."""
    if memory is None:
        return
    used, total = memory
    if total-used < ratio*total:
        raise InputError(f"B70 显存不足：剩余 {total-used:.1f} GB，大模型按比例 {ratio} 需要 {ratio*total:.1f} GB。"
                         "请先停止 B70 上的小模型，或调低显存比例 / Not enough video memory")
