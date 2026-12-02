"""Monta os conjuntos de referência, produção e controle (item 2 da Parte 2).

Uso (a partir da raiz do repositório):

    uv run --group monitoring python av2_parte2/build_datasets.py

Ponto de partida: 18 fotos reais de medidores em `data/base/`
(5 no formato do dataset de treino e 13 fotos de campo tiradas com celular).
A planilha `data/base/curadoria.csv` diz quais são "ideais" (referência).

- **Referência** (120 imagens): só as 10 bases curadas como ideais, com
  variações leves que imitam novas capturas boas do mesmo tipo (recorte de até
  12%, rotação de ±3°, brilho/contraste ±10%, JPEG de qualidade 85–95), sempre
  entregues no formato do treino (360×480).
- **Produção** (150 imagens): todas as 18 bases, na resolução nativa do
  celular, com uma mistura de condições de campo: 30% normal, 20% pouca luz,
  10% superexposição, 15% desfoque de movimento, 15% recompressão tipo
  WhatsApp e 10% foto inclinada. As próprias bases já incluem casos difíceis
  (tampa fechada, escuro, tomada no lugar do medidor, mão na frente).
- **Controle** (100 imagens): nova amostra da mesma distribuição da
  referência, com outra semente. Serve de prova de sanidade: o KS entre
  referência e controle deve ficar baixo.

Tudo é determinístico (sementes fixas): rodar de novo gera os mesmos arquivos.
Cada conjunto ganha um `manifest.csv` com a origem e a condição de cada imagem.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageFilter
from scipy.ndimage import uniform_filter1d

from common import BASE_DIR, DATA_DIR, image_features

TRAIN_SIZE = (360, 480)  # (largura, altura) usada pelo modelo
MAX_SIDE = 1600

PRODUCTION_MIX = {
    "normal": 0.30,
    "pouca_luz": 0.20,
    "superexposicao": 0.10,
    "desfoque_movimento": 0.15,
    "compressao_whatsapp": 0.15,
    "inclinada": 0.10,
}


# ---------------------------------------------------------------------------
# Transformações
# ---------------------------------------------------------------------------


def crop_to_aspect(img: Image.Image, aspect: float = 3 / 4) -> Image.Image:
    """Recorte central para a proporção largura/altura do treino (3:4)."""
    w, h = img.size
    if w / h > aspect:
        new_w = int(round(h * aspect))
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = int(round(w / aspect))
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def random_crop(img: Image.Image, rng, min_frac: float) -> tuple[Image.Image, float]:
    frac = float(rng.uniform(min_frac, 1.0))
    w, h = img.size
    cw, ch = int(w * frac), int(h * frac)
    left = int(rng.integers(0, w - cw + 1))
    top = int(rng.integers(0, h - ch + 1))
    return img.crop((left, top, left + cw, top + ch)), frac


def rotate_and_trim(img: Image.Image, angle: float) -> Image.Image:
    """Rotaciona e recorta o centro para não deixar cantos pretos."""
    w, h = img.size
    rotated = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    rad = np.deg2rad(abs(angle))
    # fator de recorte que elimina as bordas vazias (aproximação conservadora)
    k = 1.0 / (np.cos(rad) + max(w, h) / min(w, h) * np.sin(rad))
    cw, ch = int(w * k), int(h * k)
    left, top = (w - cw) // 2, (h - ch) // 2
    return rotated.crop((left, top, left + cw, top + ch))


def add_noise(img: Image.Image, rng, sigma: float) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = arr + rng.normal(0, sigma, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def motion_blur(img: Image.Image, size: int, axis: int) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    arr = uniform_filter1d(arr, size=size, axis=axis, mode="nearest")
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def encode_jpeg(img: Image.Image, quality: int) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=int(quality))
    return buffer.getvalue()


def cap_size(img: Image.Image) -> Image.Image:
    if max(img.size) > MAX_SIDE:
        img = img.copy()
        img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
    return img


def ideal_variant(img: Image.Image, rng, *, keep_original: bool = False) -> tuple[bytes, dict]:
    """Captura 'boa': variações leves, formato de treino 360×480."""
    img = crop_to_aspect(img)
    if keep_original:
        out = img.resize(TRAIN_SIZE, Image.LANCZOS)
        return encode_jpeg(out, 95), {"original": True, "quality": 95}
    img, frac = random_crop(img, rng, 0.88)
    angle = float(rng.uniform(-3, 3))
    img = rotate_and_trim(img, angle)
    b = float(rng.uniform(0.9, 1.1))
    c = float(rng.uniform(0.9, 1.1))
    img = ImageEnhance.Brightness(img).enhance(b)
    img = ImageEnhance.Contrast(img).enhance(c)
    img = crop_to_aspect(img).resize(TRAIN_SIZE, Image.LANCZOS)
    q = int(rng.integers(85, 96))
    params = {"crop_frac": frac, "angle": angle, "brightness": b, "contrast": c, "quality": q}
    return encode_jpeg(img, q), params


def production_variant(img: Image.Image, condition: str, rng) -> tuple[bytes, dict]:
    """Captura de campo na resolução do celular, com a condição sorteada."""
    img = cap_size(img)
    params: dict = {}
    if condition == "normal":
        img, frac = random_crop(img, rng, 0.85)
        angle = float(rng.uniform(-4, 4))
        img = rotate_and_trim(img, angle)
        b, c = float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.85, 1.15))
        img = ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(b)).enhance(c)
        q = int(rng.integers(80, 96))
        params = {"crop_frac": frac, "angle": angle, "brightness": b, "contrast": c}
    elif condition == "pouca_luz":
        b = float(rng.uniform(0.25, 0.5))
        sigma = float(rng.uniform(4, 10))
        img = add_noise(ImageEnhance.Brightness(img).enhance(b), rng, sigma)
        q = int(rng.integers(70, 86))
        params = {"brightness": b, "noise_sigma": sigma}
    elif condition == "superexposicao":
        b = float(rng.uniform(1.4, 1.9))
        c = float(rng.uniform(0.6, 0.85))
        img = ImageEnhance.Contrast(ImageEnhance.Brightness(img).enhance(b)).enhance(c)
        q = int(rng.integers(75, 91))
        params = {"brightness": b, "contrast": c}
    elif condition == "desfoque_movimento":
        size = int(rng.integers(9, 22))
        axis = int(rng.integers(0, 2))
        scale = max(img.size) / 1600
        img = motion_blur(img, max(3, int(size * max(scale, 0.3))), axis)
        q = int(rng.integers(75, 91))
        params = {"kernel": size, "axis": "vertical" if axis == 0 else "horizontal"}
    elif condition == "compressao_whatsapp":
        factor = float(rng.uniform(0.3, 0.5))
        w, h = img.size
        img = img.resize((max(1, int(w * factor)), max(1, int(h * factor))), Image.BILINEAR)
        q = int(rng.integers(15, 36))
        params = {"downscale": factor}
    elif condition == "inclinada":
        angle = float(rng.uniform(8, 20)) * (1 if rng.random() < 0.5 else -1)
        img = rotate_and_trim(img, angle)
        q = int(rng.integers(80, 96))
        params = {"angle": angle}
    else:
        raise ValueError(f"condição desconhecida: {condition}")
    params["quality"] = q
    return encode_jpeg(img, q), params


# ---------------------------------------------------------------------------
# Montagem
# ---------------------------------------------------------------------------


def load_bases() -> tuple[pd.DataFrame, dict[str, Image.Image]]:
    cur = pd.read_csv(BASE_DIR / "curadoria.csv")
    images = {}
    for base_id in cur["base_id"]:
        with Image.open(BASE_DIR / f"{base_id}.jpeg") as im:
            images[base_id] = im.convert("RGB")
    return cur, images


def write_set(name: str, items: list[tuple[str, str, bytes, dict]]) -> pd.DataFrame:
    out_dir = DATA_DIR / name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    rows = []
    for i, (base_id, condition, payload, params) in enumerate(items, start=1):
        fname = f"{name[:4]}_{i:03d}_{base_id}_{condition}.jpg"
        (out_dir / fname).write_bytes(payload)
        feats = image_features(payload)
        rows.append(
            {
                "file": fname,
                "set": name,
                "base_id": base_id,
                "condition": condition,
                "bytes": len(payload),
                "width": feats["width"],
                "height": feats["height"],
                "pixel_mean": feats["pixel_mean"],
                "pixel_std": feats["pixel_std"],
                "params": json.dumps(params, ensure_ascii=False),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    return manifest


def build_reference_like(images, base_ids, n: int, seed: int, include_originals: bool):
    rng = np.random.default_rng(seed)
    items = []
    per_base = int(np.ceil(n / len(base_ids)))
    for k in range(per_base):
        for base_id in base_ids:
            if len(items) >= n:
                break
            keep = include_originals and k == 0
            payload, params = ideal_variant(images[base_id], rng, keep_original=keep)
            items.append((base_id, "original" if keep else "ideal", payload, params))
    return items


def build_production(images, base_ids, n: int, seed: int):
    rng = np.random.default_rng(seed)
    counts = {c: int(round(w * n)) for c, w in PRODUCTION_MIX.items()}
    # ajusta arredondamento para fechar exatamente n
    diff = n - sum(counts.values())
    counts["normal"] += diff
    conditions = [c for c, k in counts.items() for _ in range(k)]
    rng.shuffle(conditions)
    items = []
    for condition in conditions:
        base_id = str(rng.choice(base_ids))
        payload, params = production_variant(images[base_id], condition, rng)
        items.append((base_id, condition, payload, params))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-reference", type=int, default=120)
    parser.add_argument("--n-production", type=int, default=150)
    parser.add_argument("--n-control", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    for flag in ("n_reference", "n_production", "n_control"):
        if getattr(args, flag) < 100:
            print(f"Aviso: --{flag.replace('_', '-')} < 100; o enunciado pede ao menos 100 inputs.")

    cur, images = load_bases()
    ref_ids = cur.loc[cur["referencia"] == "sim", "base_id"].tolist()
    all_ids = cur["base_id"].tolist()

    sets = {
        "reference": build_reference_like(images, ref_ids, args.n_reference, args.seed, True),
        "production": build_production(images, all_ids, args.n_production, args.seed + 1),
        "control": build_reference_like(images, ref_ids, args.n_control, args.seed + 2, False),
    }
    for name, items in sets.items():
        manifest = write_set(name, items)
        print(
            f"{name:<11} {len(manifest):>4} imagens | bases: {manifest['base_id'].nunique():>2} | "
            f"pixel_mean mediana {manifest['pixel_mean'].median():6.1f} | "
            f"{manifest['bytes'].sum() / 1e6:5.1f} MB"
        )
        if name == "production":
            print("            condições:", manifest["condition"].value_counts().to_dict())


if __name__ == "__main__":
    main()
