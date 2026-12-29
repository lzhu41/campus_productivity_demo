"""Video memory guard for models that share the discrete GPU with the large model."""
from ingest import InputError


def num(value):
    """Below 1 two decimals, one integer digit one decimal, else none; thousands separated."""
    size = abs(value)
    return format(value, f",.{2 if 0 < size < .995 else 1 if size < 9.95 else 0}f")


# GB taken on the card by one instance, rounded up from measurements on the Arc Pro B70.
NEED = dict(doc=1.0, query_embedding=1.0, rerank=1.5, asr=2.0, det=1.0, rec=.3,
            siglip=1.0, siglip_int8=1.0, whisper=2.0, vl_embedding=2.2, vl_rerank=2.2,
            vllm_embedding=1.7, vllm_rerank=1.7, vllm_vl_embedding=8.0, vllm_vl_rerank=8.0,
            std_doc_ori=.3, std_unwarp=1.5, std_det=1.5, std_line_ori=.3, std_rec=1.0, ocr_std=3.0, ocr_own=1.5,
            vllm_ocrvl=9.5, ocr_vl=0.0, ocr_vlov=4.0,
            ocrvl_ov=4.0)
# A vLLM share is of the memory the driver offers, about 1.7 GB less than the total read here.
RESERVE = .5  # Left free so that running models can still allocate work buffers.


def small(key, memory):
    """Refuse a small model that does not fit next to what already runs."""
    if memory is None:
        raise InputError("读不到 B70 显存，未启动 / B70 memory unavailable")
    free = memory[1]-memory[0]
    if free < NEED[key]+RESERVE:
        raise InputError(f"B70 显存不足：剩余 {num(free)} GB，此模型约需 {num(NEED[key])} GB。"
                         "请先停止 B70 上的其他模型，或调小大模型的显存设置 / Not enough video memory")


def bline(need, memory):
    """B-Line sizes itself to the free memory, but cannot start below a floor."""
    if memory is None:
        return
    free = memory[1]-memory[0]
    if free < need:
        raise InputError(f"B70 显存不足：剩余 {num(free)} GB，B-Line 至少需要约 {num(need)} GB。"
                         "请先停止 B70 上的其他模型 / Not enough video memory")


def large(ratio, memory):
    """vLLM takes a fixed share of the card; the small models must leave that much free."""
    if memory is None:
        return
    used, total = memory
    if total-used < ratio*total:
        raise InputError(f"B70 显存不足：剩余 {num(total-used)} GB，大模型按比例 {num(ratio)} 需要 {num(ratio*total)} GB。"
                         "请先停止 B70 上的小模型，或调低显存比例 / Not enough video memory")
