"""
AR Küp Yerleştirme Uygulaması
==============================
Kamera görüntüsü üzerine sanal küpler yerleştirin!

Kontroller:
  - Başparmak + İşaret parmağı birleştir → Küp yerleştir
  - Başparmak + Orta parmak birleştir  → Renk değiştir
  - Mevcut küpe yaklaş → Otomatik hizalanma (snap)
  - Hayalet küp → Küpün nereye yerleşeceğini gösterir

Çıkış: 'q' tuşuna bas
Tüm küpleri sil: 'c' tuşuna bas
Son küpü geri al: 'z' tuşuna bas
"""

import cv2
import math
import os
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
from mediapipe import ImageFormat

# ──────────────────────────────────────────────
# Sabitler
# ──────────────────────────────────────────────

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

CUBE_SIZE = 32
SNAP_DISTANCE = 90
PINCH_THRESHOLD = 0.045
GHOST_ALPHA = 0.30

# İzometrik ofsetler
ISO_DX = 14
ISO_DY = 10

# ── Renk paletleri (BGR) ──
# Her palet: (ön_yüz, üst_yüz, sağ_yüz, isim)
COLOR_PALETTES = [
    # Teal / Cyan
    {
        "front": (190, 160, 50),
        "top":   (220, 195, 80),
        "right": (145, 120, 30),
        "name":  "Teal",
    },
    # Kırmızı (saydam tonlar)
    {
        "front": (70, 60, 210),
        "top":   (100, 90, 240),
        "right": (40, 30, 160),
        "name":  "Kirmizi",
    },
    # Turuncu / Amber
    {
        "front": (50, 140, 230),
        "top":   (70, 170, 250),
        "right": (30, 100, 180),
        "name":  "Turuncu",
    },
    # Mor / Purple
    {
        "front": (180, 60, 160),
        "top":   (210, 90, 190),
        "right": (130, 30, 120),
        "name":  "Mor",
    },
    # Yeşil / Green
    {
        "front": (80, 190, 60),
        "top":   (110, 220, 90),
        "right": (50, 145, 30),
        "name":  "Yesil",
    },
    # Pembe / Pink
    {
        "front": (160, 80, 200),
        "top":   (190, 110, 230),
        "right": (120, 50, 155),
        "name":  "Pembe",
    },
]


# ──────────────────────────────────────────────
# Küp çizim fonksiyonları
# ──────────────────────────────────────────────

def cube_faces(cx, cy, size=CUBE_SIZE, pad=0):
    """
    İzometrik küpün 3 görünür yüzünün köşe noktalarını döndürür.
    pad: kenar genişletme (komşu birleşim çizgilerini kapatmak için)
    """
    s = size + pad

    front = np.array([
        [cx - s, cy - s],
        [cx + s, cy - s],
        [cx + s, cy + s],
        [cx - s, cy + s],
    ], np.int32)

    top = np.array([
        [cx - s,          cy - s],
        [cx - s + ISO_DX, cy - s - ISO_DY],
        [cx + s + ISO_DX, cy - s - ISO_DY],
        [cx + s,          cy - s],
    ], np.int32)

    right = np.array([
        [cx + s,          cy - s],
        [cx + s + ISO_DX, cy - s - ISO_DY],
        [cx + s + ISO_DX, cy + s - ISO_DY],
        [cx + s,          cy + s],
    ], np.int32)

    return front, top, right


def draw_cube(frame, cx, cy, palette, size=CUBE_SIZE, alpha=1.0):
    """
    Küp çiz — kenar çizgisi YOK, sadece yüz renkleri.
    Yüzler 1px genişletilir → komşu küplerle arada boşluk kalmaz.
    """
    # 1px genişletilmiş yüzler (birleşim çizgilerini kapatır)
    front, top, right = cube_faces(cx, cy, size, pad=1)

    c_front = palette["front"]
    c_top = palette["top"]
    c_right = palette["right"]

    if alpha < 1.0:
        overlay = frame.copy()
        cv2.fillPoly(overlay, [front], c_front)
        cv2.fillPoly(overlay, [top], c_top)
        cv2.fillPoly(overlay, [right], c_right)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)
    else:
        cv2.fillPoly(frame, [front], c_front)
        cv2.fillPoly(frame, [top], c_top)
        cv2.fillPoly(frame, [right], c_right)


def ghost_palette(palette, bright=False):
    """Hayalet küp için soluk renk paleti oluştur."""
    factor = 0.7 if bright else 0.45
    return {
        "front": tuple(int(c * factor) for c in palette["front"]),
        "top":   tuple(int(c * factor) for c in palette["top"]),
        "right": tuple(int(c * factor) for c in palette["right"]),
        "name":  palette["name"],
    }


# ──────────────────────────────────────────────
# Snap (yapışma) mantığı
# ──────────────────────────────────────────────

def find_snap_position(cursor_x, cursor_y, cubes, size=CUBE_SIZE):
    """
    İmleç konumuna göre mevcut küplerin yanına yapışma pozisyonu bul.
    Döndürür: (snap_pozisyon, kaynak_küp) veya (None, None)
    """
    full = size * 2
    best_pos = None
    best_source = None
    best_dist = SNAP_DISTANCE

    for (cx, cy) in cubes:
        neighbors = [
            (cx - full, cy),
            (cx + full, cy),
            (cx, cy - full),
            (cx, cy + full),
        ]

        for nx, ny in neighbors:
            occupied = any(
                abs(ex - nx) < full * 0.9 and abs(ey - ny) < full * 0.9
                for (ex, ey) in cubes
            )
            if occupied:
                continue

            dist = math.sqrt((cursor_x - nx) ** 2 + (cursor_y - ny) ** 2)
            if dist < best_dist:
                best_dist = dist
                best_pos = (nx, ny)
                best_source = (cx, cy)

    return best_pos, best_source


def draw_snap_guide(frame, ghost_pos, source_pos):
    """Snap hizalama rehber çizgisi çiz."""
    if not ghost_pos or not source_pos:
        return
    gx, gy = ghost_pos
    sx, sy = source_pos
    cv2.line(frame, (sx, sy), (gx, gy), (200, 220, 100), 1, cv2.LINE_AA)
    for px, py in [ghost_pos, source_pos]:
        cv2.rectangle(frame, (px - 3, py - 3), (px + 3, py + 3),
                      (200, 220, 100), -1, cv2.LINE_AA)


# ──────────────────────────────────────────────
# El çizimi
# ──────────────────────────────────────────────

def draw_hand_minimal(frame, landmarks, w, h):
    thumb = landmarks[4]
    index = landmarks[8]
    tx, ty = int(thumb.x * w), int(thumb.y * h)
    ix, iy = int(index.x * w), int(index.y * h)

    cv2.line(frame, (tx, ty), (ix, iy), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(frame, (tx, ty), 6, (0, 200, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (ix, iy), 6, (0, 200, 255), -1, cv2.LINE_AA)

    mid_x = (tx + ix) // 2
    mid_y = (ty + iy) // 2
    cv2.circle(frame, (mid_x, mid_y), 4, (255, 255, 255), -1, cv2.LINE_AA)


def mesafe(p1, p2):
    return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2)


# ──────────────────────────────────────────────
# Ana döngü
# ──────────────────────────────────────────────

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"HATA: Model dosyasi bulunamadi: {MODEL_PATH}")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("HATA: Kamera acilamadi!")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("AR Kup Yerlestirme Uygulamasi")
    print("Bas+Isaret birlestir → Kup yerlestir")
    print("Bas+Orta birlestir   → Renk degistir")
    print("'c' → Temizle  |  'z' → Geri al  |  'q' → Cik")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cubes = []
    was_pinching = False
    was_color_pinch = False
    pinch_cooldown = 0
    color_cooldown = 0
    current_palette_idx = 0

    with HandLandmarker.create_from_options(options) as landmarker:
        timestamp_ms = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms += 33
            results = landmarker.detect_for_video(mp_image, timestamp_ms)

            if pinch_cooldown > 0:
                pinch_cooldown -= 1
            if color_cooldown > 0:
                color_cooldown -= 1

            # Aktif renk paleti
            palette = COLOR_PALETTES[current_palette_idx]

            # ── Mevcut küpleri çiz (y sıralı) ──
            sorted_cubes = sorted(cubes, key=lambda c: c[1])
            for (cx, cy) in sorted_cubes:
                draw_cube(frame, cx, cy, palette)

            # ── El algılama ──
            ghost_pos = None
            is_pinching = False
            is_color_pinch = False

            if results.hand_landmarks:
                hand_lms = results.hand_landmarks[0]

                thumb_tip = hand_lms[4]
                index_tip = hand_lms[8]
                middle_tip = hand_lms[12]

                # İmleç: başparmak ve işaret ortası
                cursor_x = int((thumb_tip.x + index_tip.x) / 2 * w)
                cursor_y = int((thumb_tip.y + index_tip.y) / 2 * h)

                # Pinch algılama (başparmak + işaret)
                pinch_dist = mesafe(thumb_tip, index_tip)
                is_pinching = pinch_dist < PINCH_THRESHOLD

                # Renk değiştirme pinch (başparmak + orta parmak)
                color_dist = mesafe(thumb_tip, middle_tip)
                is_color_pinch = color_dist < PINCH_THRESHOLD

                # ── Renk değiştir ──
                if is_color_pinch and not was_color_pinch and color_cooldown == 0:
                    current_palette_idx = (current_palette_idx + 1) % len(COLOR_PALETTES)
                    color_cooldown = 12
                    palette = COLOR_PALETTES[current_palette_idx]

                # Snap
                snap_pos, snap_source = find_snap_position(cursor_x, cursor_y, cubes)
                ghost_pos = snap_pos if snap_pos else (cursor_x, cursor_y)
                is_snapped = snap_pos is not None

                # ── Snap rehber çizgisi ──
                if is_snapped:
                    draw_snap_guide(frame, ghost_pos, snap_source)

                # ── Hayalet küp ──
                gx, gy = ghost_pos
                if is_pinching:
                    draw_cube(frame, gx, gy, ghost_palette(palette, bright=True), alpha=0.6)
                else:
                    draw_cube(frame, gx, gy, ghost_palette(palette), alpha=GHOST_ALPHA)

                # ── Küp yerleştir ──
                if is_pinching and not was_pinching and pinch_cooldown == 0:
                    full = CUBE_SIZE * 2
                    already_exists = any(
                        abs(ex - gx) < full * 0.9 and abs(ey - gy) < full * 0.9
                        for (ex, ey) in cubes
                    )
                    if not already_exists:
                        cubes.append((gx, gy))
                        pinch_cooldown = 10

                # El çizimi
                draw_hand_minimal(frame, hand_lms, w, h)

                # Pinch göstergesi
                if is_pinching:
                    cv2.circle(frame, (cursor_x, cursor_y), 12, (0, 255, 0), 2, cv2.LINE_AA)

                # Renk değiştirme göstergesi
                if is_color_pinch:
                    mx = int((thumb_tip.x + middle_tip.x) / 2 * w)
                    my = int((thumb_tip.y + middle_tip.y) / 2 * h)
                    cv2.circle(frame, (mx, my), 14, palette["front"], 3, cv2.LINE_AA)

            was_pinching = is_pinching
            was_color_pinch = is_color_pinch

            # ── Üst bilgi paneli ──
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (350, 75), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

            cv2.putText(frame, "AR Kup Yerlestirme", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.putText(frame, f"Kup: {len(cubes)}  |  Renk: {palette['name']}", (10, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, palette["front"], 1, cv2.LINE_AA)

            # Renk paleti göstergesi (küçük kareler)
            for i, pal in enumerate(COLOR_PALETTES):
                px = 10 + i * 22
                py = 60
                thickness = -1
                cv2.rectangle(frame, (px, py), (px + 16, py + 10), pal["front"], thickness)
                if i == current_palette_idx:
                    cv2.rectangle(frame, (px - 1, py - 1), (px + 17, py + 11), (255, 255, 255), 1)

            # ── Alt bilgi ──
            cv2.putText(frame, "Bas+Isaret: Yerlestir | Bas+Orta: Renk | 'z': Geri | 'c': Sil | 'q': Cik",
                        (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 150, 150), 1, cv2.LINE_AA)

            cv2.imshow("AR Kup Yerlestirme", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                cubes.clear()
            elif key == ord('z') and cubes:
                cubes.pop()

    cap.release()
    cv2.destroyAllWindows()
    print("Uygulama kapatildi.")


if __name__ == "__main__":
    main()
