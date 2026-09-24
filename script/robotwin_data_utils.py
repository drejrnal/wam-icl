"""Shared paths, serialization and reconstruction exports for RoboTwin preparation."""

import hashlib
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


MODEL_ROOT = Path('/mnt/oss_models/va_wam_icl/zero-wam')


DATASET_ROOT = Path(
    '/mnt/oss_models/va_wam_icl/downloads/'
    'robotwin-clean-and-aug-lerobot-datasets/lerobot_robotwin_eef_clean_50'
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_video(path, frames, fps):
    import imageio.v2 as imageio

    with imageio.get_writer(
        str(path), fps=fps, codec='libx264', quality=8, macro_block_size=1,
        # Fragmented MP4 works on object-storage mounts that do not support
        # seeking back to rewrite the container header during finalization.
        ffmpeg_params=['-movflags', '+frag_keyframe+empty_moov+default_base_moof'],
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    # FFmpeg can report finalization errors only on stderr. Decode the actual
    # saved video so a broken export cannot be recorded as a successful export.
    reader = imageio.get_reader(str(path))
    try:
        count = 0
        for frame in reader:
            if tuple(frame.shape) != tuple(frames[0].shape):
                raise ValueError(f'Exported video dimensions changed: {path}')
            count += 1
        if count != len(frames):
            raise ValueError(f'Exported {path} has {count} frames; expected {len(frames)}')
    finally:
        reader.close()


def comparison_frames(source, decoded):
    import numpy as np
    from PIL import Image, ImageDraw

    for index, (left, right) in enumerate(zip(source, decoded)):
        pair = Image.fromarray(np.concatenate([left, right], axis=1))
        canvas = Image.new('RGB', (pair.width, pair.height + 24), '#18202a')
        canvas.paste(pair, (0, 24))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 6), f'Preprocessed source | frame {index}', fill='white')
        draw.text((left.shape[1] + 8, 6), 'Decoded saved latent', fill='white')
        yield np.asarray(canvas)
