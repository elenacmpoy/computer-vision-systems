#!/usr/bin/env python

import argparse
import os
import sys
import yaml

parser = argparse.ArgumentParser(description="YOLO custom training")
parser.add_argument('--data', type=str, default='mydata.yaml',
                    help='Dataset YAML config file')
parser.add_argument('--model', type=str, default='yolo11n.pt',
                    help='Base model (yolo11n.pt, yolo11s.pt, etc.)')
parser.add_argument('--epochs', type=int, default=200,
                    help='Number of training epochs')
parser.add_argument('--imgsz', type=int, default=640,
                    help='Training image size')
parser.add_argument('--batch', type=int, default=16,
                    help='Batch size (-1 for auto)')
parser.add_argument('--resume', action='store_true',
                    help='Resume interrupted training')
parser.add_argument('--generate-yaml', action='store_true',
                    help='Generate dataset YAML and exit (use with --classes)')
parser.add_argument('--classes', type=str, default='objeto',
                    help='Comma-separated class names for YAML generation')
parser.add_argument('--basedir', type=str, default='.',
                    help='Dataset base directory')
args = parser.parse_args()


def generate_yaml(classes, basedir, outpath):
    class_list = [c.strip() for c in classes.split(',')]
    names = {i: name for i, name in enumerate(class_list)}

    config = {
        'path': os.path.abspath(basedir),
        'train': 'train',
        'val': 'val',
        'test': 'train',
        'names': names
    }

    with open(outpath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    print(f"[YAML] Generated '{outpath}':")
    print(f"  path:    {config['path']}")
    print(f"  classes: {names}")

    for split in ['train', 'val']:
        img_dir = os.path.join(basedir, split, 'images')
        lbl_dir = os.path.join(basedir, split, 'labels')
        n_img = len(os.listdir(img_dir)) if os.path.isdir(img_dir) else 0
        n_lbl = len(os.listdir(lbl_dir)) if os.path.isdir(lbl_dir) else 0
        print(f"  {split}: {n_img} images, {n_lbl} labels")

    return config


if args.generate_yaml:
    generate_yaml(args.classes, args.basedir, args.data)
    sys.exit(0)

if not os.path.exists(args.data):
    print(f"[Error] Dataset config '{args.data}' not found.")
    print(f"  Generate it with:  python train.py --generate-yaml --classes mano,taza")
    sys.exit(1)

with open(args.data) as f:
    cfg = yaml.safe_load(f)
    print(f"[Dataset] {args.data}")
    print(f"  path:    {cfg.get('path', '?')}")
    print(f"  classes: {cfg.get('names', {})}")

train_imgs = os.path.join(cfg['path'], cfg['train'], 'images')
val_imgs   = os.path.join(cfg['path'], cfg['val'], 'images')
n_train = len(os.listdir(train_imgs)) if os.path.isdir(train_imgs) else 0
n_val   = len(os.listdir(val_imgs))   if os.path.isdir(val_imgs)   else 0
print(f"  train: {n_train} images")
print(f"  val:   {n_val} images")

if n_train == 0:
    print("[Error] No training images found. Run autolabel.py first.")
    sys.exit(1)
if n_val == 0:
    print("[Warning] No validation images. Copy some from train/ to val/.")
    print("  Continuing anyway (will use train for validation)...")

from ultralytics import YOLO

if args.resume:
    print(f"\n[Training] Resuming training...")
    model = YOLO(args.model)
    results = model.train(resume=True)
else:
    print(f"\n[Training] Starting from {args.model}")
    print(f"  epochs: {args.epochs}")
    print(f"  imgsz:  {args.imgsz}")
    print(f"  batch:  {args.batch}")

    model = YOLO(args.model)
    results = model.train(
        data=os.path.abspath(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        augment=True,
        patience=0,
        verbose=True
    )

print("\n[Done] Training complete.")
print(f"  Best model: {model.trainer.best}")
print(f"  Copy it:    cp {model.trainer.best} mymodel.pt")
print(f"  Test it:    python detect.py --model mymodel.pt")
