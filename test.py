import argparse
import zipfile
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmseg.apis import inference_model, init_model


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_FILE = PROJECT_ROOT / 'config.py'
CHECKPOINT_FILE = PROJECT_ROOT / 'MBSeg.pth'
PRIVATE_MODEL_FILE = PROJECT_ROOT / 'MBSeg.py'

IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')

ID2COLOR = {
    0: (0, 0, 0),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (255, 255, 0),
    4: (0, 255, 255),
    5: (255, 0, 255),
    6: (128, 128, 128),
}


def prepare_input_dir(input_dir: Path) -> Path:
    if input_dir.is_dir():
        return input_dir

    zip_path = input_dir.with_suffix('.zip')
    if zip_path.is_file():
        print(f'Extracting {zip_path.name}...')
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(PROJECT_ROOT)
        return input_dir

    dataset_zip = PROJECT_ROOT / 'datasets.zip'
    dataset_image_dir = PROJECT_ROOT / 'datasets' / 'images'
    if dataset_image_dir.is_dir():
        return dataset_image_dir
    if dataset_zip.is_file():
        print(f'Extracting {dataset_zip.name}...')
        with zipfile.ZipFile(dataset_zip, 'r') as zf:
            zf.extractall(PROJECT_ROOT)
        if dataset_image_dir.is_dir():
            return dataset_image_dir

    raise FileNotFoundError(
        f'Input directory not found: {input_dir}. '
        f'Create it or place {zip_path.name} or datasets.zip next to test.py.'
    )


def parse_args():
    parser = argparse.ArgumentParser(description='Run MBSeg inference.')
    parser.add_argument(
        '--input-dir',
        default=str(PROJECT_ROOT / 'datasets' / 'images'),
        help='Directory containing input images. If missing, datasets.zip is extracted automatically.',
    )
    parser.add_argument(
        '--output-dir',
        default=str(PROJECT_ROOT / 'results' / 'MBSeg'),
        help='Directory for predicted color masks.',
    )
    parser.add_argument(
        '--device',
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Inference device, e.g. cuda:0 or cpu.',
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not PRIVATE_MODEL_FILE.is_file():
        raise FileNotFoundError(
            'MBSeg.py is required to register the private model architecture '
            'before loading MBSeg.pth. It is intentionally excluded from the '
            'public repository before paper acceptance; please request the '
            'reviewer evaluation file from the authors.'
        )

    input_dir = prepare_input_dir(Path(args.input_dir))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = init_model(str(CONFIG_FILE), str(CHECKPOINT_FILE), device=args.device)

    img_paths = sorted([
        p for p in input_dir.rglob('*')
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])
    print(f'Found {len(img_paths)} images.')

    for idx, img_path in enumerate(img_paths, 1):
        save_path = output_dir / img_path.name

        result = inference_model(model, str(img_path))
        mask = result.pred_sem_seg.data.squeeze(0).cpu().numpy().astype(np.uint8)

        h, w = mask.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)

        for cls_id, color in ID2COLOR.items():
            color_mask[mask == cls_id] = color

        mmcv.imwrite(color_mask[..., ::-1], str(save_path))
        print(f'[{idx}/{len(img_paths)}] Saved: {save_path}')

    print('All masks generated.')


if __name__ == '__main__':
    main()
