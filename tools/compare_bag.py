#!/usr/bin/env python3
"""
compare_bag.py  -  Eski ve yeni segmentasyon son işlemesini aynı rosbag üzerinde karşılaştırır.

Her işlenen kare için 3 varyant:
  A) ESKİ        : mevcut kod (BGR hatası + preprocessing_mask)
  B) RENK FIX    : RGB düzeltilmiş + eski preprocessing_mask
  C) YENİ        : RGB düzeltilmiş + road_postproc.postprocess_road
Her varyantın maskesi utils_path ile path planning'e sokulup direksiyon açısı hesaplanır.

Çıktılar (--out klasörü):
  compare.mp4    : RGB | A | B | C  (2x2, direksiyon açıları yazılı)
  steering.csv   : kare bazında açı değerleri
  steering.png   : açıların zaman grafiği
  diff_*.png     : A ile C'nin çok farklı olduğu kareler

Kullanım (workspace source edilmiş terminalde):
  python3 compare_bag.py --bag ~/bags/bozuk_yol --topic /zed/zed_node/rgb/image_rect_color \
      --weights /home/bylogix/AD-SEM/src/shared_objects/src/shared_objects/TwinLiteNetPlus/pretrained/twinliteplus_pretrained/large.pth
"""
import argparse
import csv
import math
import os
import sys
from argparse import Namespace

import cv2
import numpy as np
import torch
import yaml
from cv_bridge import CvBridge
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import rosbag2_py

from shared_objects.utils_model import preprocessing_image_no_normalisation, preprocessing_mask
from shared_objects.road_postproc import postprocess_road


def load_twinliteplus_class(twinlite_root):
    """Önce shared_objects içindeki kopyayı, yoksa --twinlite-root'taki repo'yu dener."""
    try:
        from shared_objects.TwinLiteNetPlus.model.model import TwinLiteNetPlus
        print("[bilgi] TwinLiteNetPlus: shared_objects içinden yüklendi")
        return TwinLiteNetPlus
    except ModuleNotFoundError:
        pass
    root = os.path.expanduser(twinlite_root)
    if not os.path.isfile(os.path.join(root, "model", "model.py")):
        raise SystemExit(f"TwinLiteNetPlus bulunamadı. --twinlite-root ile repo klasörünü verin (şu an: {root})")
    sys.path.insert(0, root)   # repo içindeki 'from model import config' için kök dizin gerekli
    from model.model import TwinLiteNetPlus
    print(f"[bilgi] TwinLiteNetPlus: {root} içinden yüklendi")
    return TwinLiteNetPlus

try:
    import shared_objects.utils_path as up
    HAVE_PATH = True
except Exception as e:  # utils_path import edilemezse sadece maske karşılaştırılır
    print(f"[uyarı] utils_path import edilemedi, direksiyon hesaplanmayacak: {e}")
    HAVE_PATH = False

def open_bag(path):
    meta = os.path.join(path, "metadata.yaml")
    storage = "sqlite3"
    if os.path.exists(meta):
        with open(meta) as f:
            storage = yaml.safe_load(f)["rosbag2_bagfile_information"]["storage_identifier"]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=path, storage_id=storage),
                rosbag2_py.ConverterOptions("", ""))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    return reader, types


# utils_path global değişkenlerle durum tutuyor. Üç varyant aynı modülü kullandığı için
# "bir önceki kare" bilgisi (LATERAL_DISTANCE, prev_curvature) varyantlar arasında karışmasın diye
# her varyantın durumunu ayrı saklayıp her çağrıdan önce geri yüklüyoruz.
# LANE_PIXELS / scale_factor (ilk karedeki yol genişliğinden ölçek) bilerek ortak: üçü aynı ölçekle ölçülsün.
_PER_VARIANT = ("LATERAL_DISTANCE", "prev_curvature")
_states = {}


def steering_from_mask(mask, rgb, variant, wheelbase=1.6, gain=0.0):
    """path_planning.image_callback ile aynı hesap. Dönüş: (açı_derece, lateral_m)."""
    if not HAVE_PATH:
        return float("nan"), float("nan")
    st = _states.setdefault(variant, {"LATERAL_DISTANCE": 0, "prev_curvature": None})
    for k in _PER_VARIANT:
        setattr(up, k, st[k])
    try:
        edges = up.processing_mask(mask, rgb, show=False)
        res = up.computing_lateral_distance(edges, show=False)
        lat, lon = res[0], res[1]   # bu utils_path: (lateral_m, long_m, midpoints)
    except Exception as e:
        print(f"[uyarı] path hesabı hata verdi ({variant}): {e}")
        return float("nan"), float("nan")
    finally:
        for k in _PER_VARIANT:
            st[k] = getattr(up, k)
    if lat is None:
        return float("nan"), float("nan")
    if lat == -np.inf:
        return -40.0, lat
    if lat == np.inf:
        return 40.0, lat
    d = (lon + gain) ** 2 + lat ** 2
    return math.degrees(math.atan2(2 * wheelbase * lat, d)), lat


def panel(img, title, steer):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (640, 360))
    txt = title if math.isnan(steer) else f"{title}  steer={steer:+.1f} deg"
    cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
    cv2.putText(img, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--topic", required=True, help="RGB görüntü topic'i (Image ya da CompressedImage)")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", default="compare_out")
    ap.add_argument("--every", type=int, default=9, help="her N. kareyi işle (seg_node ile aynı: 9)")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--max-hole-saturation", type=float, default=80)
    ap.add_argument("--no-fill", action="store_true")
    ap.add_argument("--twinlite-root", default="~/TwinLiteNetPlus",
                    help="shared_objects içinde TwinLiteNetPlus yoksa kullanılacak repo klasörü")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    TwinLiteNetPlus = load_twinliteplus_class(args.twinlite_root)
    model = TwinLiteNetPlus(Namespace(config="large")).cuda()
    model.load_state_dict(torch.load(args.weights))
    model.eval()

    reader, types = open_bag(args.bag)
    if args.topic not in types:
        raise SystemExit(f"Topic bulunamadı. Bag'deki topic'ler:\n  " + "\n  ".join(types))
    msg_type = get_message(types[args.topic])
    compressed = types[args.topic].endswith("CompressedImage")
    reader.set_filter(rosbag2_py.StorageFilter(topics=[args.topic]))
    bridge = CvBridge()

    writer = None
    rows = []
    n_seen = n_done = 0
    while reader.has_next():
        _, data, t_ns = reader.read_next()
        n_seen += 1
        if n_seen % args.every != 0:
            continue
        msg = deserialize_message(data, msg_type)
        if compressed:
            rgb = cv2.cvtColor(bridge.compressed_imgmsg_to_cv2(msg), cv2.COLOR_BGR2RGB)
        else:
            rgb = bridge.imgmsg_to_cv2(msg, "rgb8")   # seg_node ile aynı

        with torch.no_grad():
            # A) eski: fonksiyon içinde ::-1 var -> modele BGR gider
            t_old, dw, dh = preprocessing_image_no_normalisation(rgb, "twinplus")
            seg_old, _ = model(t_old)
            # B/C) renk düzeltilmiş: önceden ters çevirip veriyoruz, içerideki ::-1 ile RGB olur
            t_fix, _, _ = preprocessing_image_no_normalisation(np.ascontiguousarray(rgb[:, :, ::-1]), "twinplus")
            seg_fix, _ = model(t_fix)

        m_a = preprocessing_mask(seg_old, dw, dh, orig_shape=rgb.shape[:2], improve=True)
        m_b = preprocessing_mask(seg_fix, dw, dh, orig_shape=rgb.shape[:2], improve=True)
        m_c = postprocess_road(seg_fix, out_hw=(720, 1280),
                               pad_tb=int(round(dh - 0.1)), pad_lr=int(round(dw - 0.1)),
                               fill_holes=not args.no_fill,
                               rgb=cv2.resize(rgb, (1280, 720)),
                               max_hole_saturation=args.max_hole_saturation)

        rgb720 = cv2.resize(rgb, (1280, 720))
        # C önce: utils_path ölçeği (LANE_PIXELS) ilk çağrıda belirleniyor, en temiz maskeden alınsın
        s_c, l_c = steering_from_mask(m_c, rgb720, "C")
        s_a, l_a = steering_from_mask(m_a, rgb720, "A")
        s_b, l_b = steering_from_mask(m_b, rgb720, "B")
        diff = float(np.mean(m_a != m_c))
        rows.append([n_done, t_ns, s_a, s_b, s_c, diff, l_a, l_b, l_c])

        bgr = cv2.cvtColor(rgb720, cv2.COLOR_RGB2BGR)
        top = np.hstack([panel(bgr, f"#{n_done} RGB", float("nan")), panel(m_a, "A ESKI", s_a)])
        bot = np.hstack([panel(m_b, "B RENK FIX", s_b), panel(m_c, "C YENI", s_c)])
        frame = np.vstack([top, bot])
        if writer is None:
            writer = cv2.VideoWriter(os.path.join(args.out, "compare.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), 5, frame.shape[1::-1])
        writer.write(frame)
        if diff > 0.02:
            cv2.imwrite(os.path.join(args.out, f"diff_{n_done:05d}.png"), frame)

        n_done += 1
        if n_done % 20 == 0:
            print(f"{n_done} kare işlendi")
        if args.max_frames and n_done >= args.max_frames:
            break

    if writer:
        writer.release()
    with open(os.path.join(args.out, "steering.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "t_ns", "steer_old", "steer_colorfix", "steer_new", "mask_diff_A_vs_C",
                    "lat_m_old", "lat_m_colorfix", "lat_m_new"])
        w.writerows(rows)

    if rows and HAVE_PATH:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        r = np.array(rows, dtype=float)
        plt.figure(figsize=(12, 4))
        plt.plot(r[:, 0], r[:, 2], label="A eski", alpha=0.8)
        plt.plot(r[:, 0], r[:, 3], label="B renk fix", alpha=0.8)
        plt.plot(r[:, 0], r[:, 4], label="C yeni", alpha=0.8)
        plt.xlabel("işlenen kare")
        plt.ylabel("direksiyon (derece)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "steering.png"), dpi=120)
        for name, col in (("A eski", 2), ("B renk fix", 3), ("C yeni", 4)):
            s = r[:, col][~np.isnan(r[:, col])]
            if len(s) > 1:
                print(f"{name:11s}  ort|açı|={np.mean(np.abs(s)):5.2f}  "
                      f"max|açı|={np.max(np.abs(s)):5.1f}  "
                      f"kareler arası ort. sıçrama={np.mean(np.abs(np.diff(s))):5.2f} derece")
    print(f"Bitti: {n_done} kare -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()