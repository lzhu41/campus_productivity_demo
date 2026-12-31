"""Picture input of the Qwen3-VL embedding and reranker services that run on OpenVINO Runtime.

The graphs are static: a picture is 640x480, so it is scaled to fit and padded with white.
The reranker's picture graph holds one picture as exported; reshaped to PAIR_LENGTH it holds the
query's and the document's. A model folder takes pictures when it also holds vision/ and image/ (and, for the
reranker, embed_tokens_fp16.npy); without them the service takes words only.
"""

import base64

WIDTH, HEIGHT = 640, 480
PATCH, MERGE, FRAMES = 16, 2, 2  # pixels of a patch, patches merged a side, frames per patch
GRID_W, GRID_H = WIDTH//(PATCH*MERGE), HEIGHT//(PATCH*MERGE)
TOKENS = GRID_W*GRID_H  # places a picture takes in the language model
HIDDEN = 2048
# static lengths of the two language-model graphs: the picture and the words around it
EMBED_LENGTH, RERANK_LENGTH = 360, 464
PAIR_LENGTH = 800  # two pictures and the words around them
PAD, IMAGE_PAD = 151643, 151655  # <|endoftext|>, <|image_pad|>
PLACE = "<|vision_start|>"+"<|image_pad|>"*TOKENS+"<|vision_end|>"


def takes_pictures(folder, kind):
    files = [folder/graph/"1"/name for graph in ("vision", "image") for name in ("model.xml", "model.bin")]
    if kind == "vl_rerank":
        files.append(folder/"embed_tokens_fp16.npy")
    return all(path.is_file() and not path.is_symlink() for path in files)


def pixels(data):
    """A base64 picture file as the patches the vision graph reads: [patches, 1536]."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unreadable image")
    height, width = image.shape[:2]
    scale = min(WIDTH/width, HEIGHT/height)
    width, height = max(1, round(width*scale)), max(1, round(height*scale))
    canvas = np.full((HEIGHT, WIDTH, 3), 255, np.uint8)
    top, left = (HEIGHT-height)//2, (WIDTH-width)//2
    canvas[top:top+height, left:left+width] = cv2.resize(image, (width, height), interpolation=cv2.INTER_CUBIC)
    tensor = (cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype("float32")/127.5-1).transpose(2, 0, 1)
    rows, columns = HEIGHT//PATCH, WIDTH//PATCH
    # Qwen's patch order: blocks of MERGE x MERGE patches, each patch with its frames repeated
    blocks = tensor.reshape(3, rows//MERGE, MERGE, PATCH, columns//MERGE, MERGE, PATCH)
    patches = blocks.transpose(1, 4, 2, 5, 0, 3, 6).reshape(rows*columns, 3, 1, PATCH*PATCH)
    return np.ascontiguousarray(np.repeat(patches, FRAMES, axis=2).reshape(rows*columns, -1))


def starts(ids):
    """Where each picture begins."""
    return [i for i, token in enumerate(ids) if token == IMAGE_PAD and (not i or ids[i-1] != IMAGE_PAD)]


def positions(ids, length):
    """Three-axis positions [3, 1, length] of words around pictures, and where the first starts."""
    import numpy as np
    found = np.zeros((3, length), np.int64)
    place = np.arange(TOKENS)
    at = number = 0
    for start in starts(ids):
        found[:, at:start] = number+np.arange(start-at)
        number += start-at
        at = start+TOKENS
        found[0, start:at] = number
        found[1, start:at] = number+place//GRID_W
        found[2, start:at] = number+place % GRID_W
        number += max(GRID_H, GRID_W)
    found[:, at:] = number+np.arange(length-at)
    return found[:, None, :], starts(ids)[0]


def padded(ids, length):
    import numpy as np
    tokens = np.full((1, length), PAD, dtype=np.int64)
    tokens[0, :len(ids)] = ids
    return tokens, np.array([len(ids)-1], dtype=np.int64)


def shorten(ids, length):
    """Cut words, never the picture or the closing template."""
    over = len(ids)-length
    if over <= 0:
        return ids
    start = ids.index(IMAGE_PAD)-1  # <|vision_start|>
    end = start+TOKENS+2
    after = ids[end:-5]
    if len(after) >= over:
        return ids[:end]+after[:len(after)-over]+ids[-5:]
    over -= len(after)
    return ids[:start-over]+ids[start:end]+ids[-5:]


def embed_inputs(ids):
    tokens, last = padded(ids, EMBED_LENGTH)
    return tokens, positions(ids, EMBED_LENGTH)[0], last


def rerank_inputs(ids, table, *seen):
    """The reranker's language model takes vectors: the words from the table, each picture
    from the vision graph, and the three layers of it that are added inside the model."""
    import numpy as np
    length = RERANK_LENGTH if len(seen) == 1 else PAIR_LENGTH
    tokens, last = padded(ids, length)
    where = positions(ids, length)[0]
    embeds = np.asarray(table[tokens[0]], dtype=np.float32)
    deep = np.zeros((3, length, HIDDEN), np.float32)
    for first, picture in zip(starts(ids), seen):
        embeds[first:first+TOKENS] = picture[0]
        deep[:, first:first+TOKENS] = picture[1:]
    return embeds[None], where, deep, last
