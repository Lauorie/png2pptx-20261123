"""Render native shapes to pixels through the office renderer."""

from typing import Any, Sequence, Tuple

import fcntl
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
import fitz
from PIL import Image
from ..common import sha


PDF_CROP_PROTOCOL = 'direct_pdf_crop.1'


# PyMuPDF document operations must not run concurrently in the case threads.
_PDF_LOCK = threading.Lock()


def render_native(pptx: Path, output: Path, size: Sequence[Any], timeout: float = 180) -> Path:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cmd = [
        'libreoffice',
        '-env:UserInstallation=' + (output / 'profile').resolve().as_uri(),
        '--headless',
        '--convert-to',
        'pdf',
        '--outdir',
        str(output.resolve()),
        str(Path(pptx).resolve()),
    ]
    slot = None
    environment = None
    lock_root = os.environ.get('PPT_RENDER_LOCK_DIR')
    renderer = os.environ.get('PPT_LIBREOFFICE_RAW')
    if lock_root and renderer:
        root = Path(lock_root)
        root.mkdir(parents=True, exist_ok=True)
        while slot is None:
            for index in range(2):
                handle = (root / str(index)).open('a')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                slot = handle
                break
            if slot is None:
                time.sleep(0.1)
        cmd[0] = renderer
        environment = dict(os.environ)
        environment.pop('PPT_RENDER_LOCK_DIR', None)
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout, env=environment
        )
    finally:
        if slot is not None:
            slot.close()
    (output / 'libreoffice.log').write_text(proc.stdout)
    pdf = output / (Path(pptx).stem + '.pdf')
    if proc.returncode or not pdf.exists():
        raise RuntimeError('Native PPT render failed: ' + proc.stdout[-1000:])
    with _PDF_LOCK, fitz.open(pdf) as doc:
        if len(doc) != 1:
            raise ValueError('Expected a single-slide PPT render')
        page = doc[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(size[0] / page.rect.width, size[1] / page.rect.height), alpha=False)
        image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        if image.size != tuple(size):
            image = image.resize(size, Image.Resampling.LANCZOS)
        image.save(output.parent / 'native.png')
    shutil.copy2(pdf, output.parent / 'native.pdf')
    return output.parent / 'native.png'


def render_pdf_crop(
    pdf: Path,
    source_size: Tuple[Any, ...],
    box: Sequence[Any],
    size: Tuple[Any, ...],
    scale: float,
    offset: Sequence[Any],
) -> Tuple[Any, ...]:
    """Rasterize the actual PPT PDF once, on the CLEAN crop's pixel grid.

    Map the full PDF page to original-image coordinates, then apply exactly the
    same crop, isotropic scale and fractional padding as the source crop. A
    crop-sized PDF canvas clips the vector page before rasterization, avoiding
    both whole-page high-resolution buffers and enlarged low-resolution PNGs.
    """
    pdf = Path(pdf)
    with _PDF_LOCK, fitz.open(pdf) as source, fitz.open() as local:
        if not source.is_pdf:
            raise ValueError('Expected a native PPT PDF, not a raster image')
        if len(source) != 1:
            raise ValueError('Expected a single-slide PPT PDF')
        page = local.new_page(width=size[0], height=size[1])
        x0 = -box[0] * scale + offset[0]
        y0 = -box[1] * scale + offset[1]
        destination = fitz.Rect(x0, y0, x0 + source_size[0] * scale, y0 + source_size[1] * scale)
        if source[0].get_contents():
            page.show_pdf_page(destination, source, 0, keep_proportion=False)
        pix = page.get_pixmap(matrix=fitz.Matrix(1, 1), colorspace=fitz.csRGB, alpha=False)
        image = Image.frombytes('RGB', (pix.width, pix.height), pix.samples)
        if image.size != tuple(size):
            raise ValueError('PDF crop does not match the CLEAN pixel grid')
        metadata = {
            'method': PDF_CROP_PROTOCOL,
            'path': str(pdf.resolve()),
            'sha256': sha(pdf),
            'page_index': 0,
            'page_size_pt': list(source[0].rect),
            'page_rect_display': list(destination),
        }
    return image, metadata
