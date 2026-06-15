from pathlib import Path

DATASET_DIR = Path('dataset')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def count_images(folder: Path) -> int:
    return sum(1 for p in folder.rglob('*') if p.suffix.lower() in IMAGE_EXTS)


def main():
    if not DATASET_DIR.exists():
        print('❌ dataset folder not found.')
        print('Create a folder named dataset and put your plant disease dataset inside it.')
        return

    train_dir = DATASET_DIR / 'train'
    valid_dir = DATASET_DIR / 'valid'
    test_dir = DATASET_DIR / 'test'

    if train_dir.exists():
        print('✅ Format A detected: dataset/train folder found')
        split_dirs = [d for d in [train_dir, valid_dir, test_dir] if d.exists()]
        for split in split_dirs:
            print(f'\n📁 {split}')
            classes = [d for d in split.iterdir() if d.is_dir()]
            print(f'Classes: {len(classes)}')
            print(f'Images : {count_images(split)}')
            for cls in classes[:10]:
                print(f'  - {cls.name}: {count_images(cls)} images')
            if len(classes) > 10:
                print(f'  ... and {len(classes) - 10} more classes')
    else:
        print('✅ Format B detected: class folders directly inside dataset')
        classes = [d for d in DATASET_DIR.iterdir() if d.is_dir()]
        print(f'Classes: {len(classes)}')
        print(f'Images : {count_images(DATASET_DIR)}')
        for cls in classes[:20]:
            print(f'  - {cls.name}: {count_images(cls)} images')
        if len(classes) > 20:
            print(f'  ... and {len(classes) - 20} more classes')


if __name__ == '__main__':
    main()
