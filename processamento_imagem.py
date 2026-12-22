"""
processamento_imagem.py  — substituto drop-in (mantém interface original)

Pipeline híbrido de 2 passes:
  PASSO 1 (localização) — subtração de fundo morfológica:
    • Cria um fundo artificial com MORPH_CLOSE (kernel 151x151).
    • Subtrai a imagem real → realça tudo que é diferente do fundo (sementes).
    • Threshold fixo (t=30) + abertura removem ruído/poeira.
    → Encontra TODAS as sementes (claras e escuras), mas com contornos
      grossos contaminados pela sombra/penumbra.

  PASSO 2 (precisão) — contornos Canny:
    • Filtro bilateral preserva bordas reais e mata a textura do difusor.
    • Canny (12, 40) encontra os limites EXATOS das sementes.
    • MORPH_CLOSE (5x5) sela pequenas lacunas nos contornos.
    • Para cada semente do Passo 1, encontra e usa o contorno Canny
      correspondente (pelo critério de sobreposição + ponto interior).
    • Aplica convexHull → forma limpa e precisa.
    → Circularidade 0.87–0.97 vs 0.19–0.35 sem refinamento.

Mantém a interface original: ProcessadorImagem.obter_contornos() →
  (img, gray, thresh_clean, contornos, px_por_cm)
"""

import cv2
import numpy as np
import os


# ── Parâmetros ────────────────────────────────────────────────────────────────
WOOD_MARGIN             = 50    # px — margem fixa que corta a borda de madeira
BG_KERNEL_SIZE          = 151   # px — kernel do fundo estimado (> maior semente)
BG_THRESHOLD            = 30    # diferença mínima fundo−imagem para detectar semente
MIN_SEED_AREA           = 300   # px² — descarta ruídos
MAX_SEED_AREA           = 30000 # px²
MAX_ASPECT_RATIO        = 3.5
MIN_CIRCULARITY         = 0.25
BORDER_MARGIN           = 10    # px — ignora sementes tocando a borda da ROI
BILATERAL_D             = 9     # parâmetro do filtro bilateral
BILATERAL_SIGMA_COLOR   = 20
BILATERAL_SIGMA_SPACE   = 20
CANNY_LOW               = 12
CANNY_HIGH              = 40


# ── Funções internas ──────────────────────────────────────────────────────────

def _estimar_fundo(gray_roi):
    """Estima o fundo da mesa LED por fechamento morfológico."""
    blurred = cv2.GaussianBlur(gray_roi, (5, 5), 0)
    kernel_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                          (BG_KERNEL_SIZE, BG_KERNEL_SIZE))
    bg_est = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel_bg)
    diff = cv2.subtract(bg_est, blurred)
    return diff


def _localizar_sementes(diff, roi_shape):
    """
    Passo 1: localização grosseira por limiar fixo na imagem de diferença.
    Devolve lista de (centro_x, centro_y, x, y, w, h) em coords da ROI.
    """
    rh, rw = roi_shape
    _, thresh = cv2.threshold(diff, BG_THRESHOLD, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k)

    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    seeds = []
    for c in cnts:
        area = cv2.contourArea(c)
        x, y, cw, ch = cv2.boundingRect(c)
        if (x <= BORDER_MARGIN or y <= BORDER_MARGIN
                or x + cw >= rw - BORDER_MARGIN
                or y + ch >= rh - BORDER_MARGIN):
            continue
        ratio = max(cw, ch) / max(min(cw, ch), 1)
        if MIN_SEED_AREA < area < MAX_SEED_AREA and ratio < MAX_ASPECT_RATIO:
            M = cv2.moments(c)
            cx = int(M["m10"] / M["m00"]) if M["m00"] > 0 else x + cw // 2
            cy = int(M["m01"] / M["m00"]) if M["m00"] > 0 else y + ch // 2
            seeds.append((cx, cy, x, y, cw, ch, c))
    return seeds, thresh


def _contornos_canny(roi_bgr):
    """
    Passo 2: encontra contornos de precisão via Canny no ROI inteiro.
    Devolve lista de contornos.
    """
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    bilateral = cv2.bilateralFilter(gray,
                                    BILATERAL_D,
                                    BILATERAL_SIGMA_COLOR,
                                    BILATERAL_SIGMA_SPACE)
    edges = cv2.Canny(bilateral, CANNY_LOW, CANNY_HIGH)

    # Fecha pequenas lacunas nos contornos
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)

    cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def _casar_contornos(seed_locs, canny_cnts, roi_gray):
    """
    Passo 2.5: Combinação via Luz + Watershed Local + Filtro de Solidez.
    A propriedade de "Solidity" barra ruídos e sombras antes que o 
    ConvexHull os transforme em polígonos válidos.
    """
    roi_shape = roi_gray.shape
    rh, rw = roi_shape
    mask_sementes = np.zeros(roi_shape, dtype=np.uint8)
    sementes_desenhadas = set()

    # 1. Desenha contornos Canny validados
    for ce in canny_cnts:
        area_e = cv2.contourArea(ce)
        # Trava de segurança: Ignora poeira e ignora contornos GIGANTES 
        # que são as linhas de sombra acompanhando a parede da mesa.
        if not (MIN_SEED_AREA * 0.3 < area_e < MAX_SEED_AREA * 4): 
            continue
            
        is_valid = False
        for i, (cx, cy, bx, by, bw, bh, c_bruto) in enumerate(seed_locs):
            if cv2.pointPolygonTest(ce, (float(cx), float(cy)), False) >= 0:
                is_valid = True
                sementes_desenhadas.add(i)

        if is_valid:
            cv2.drawContours(mask_sementes, [ce], -1, 255, -1)

    # 2. Fallback de luz
    for i, (cx, cy, bx, by, bw, bh, c_bruto) in enumerate(seed_locs):
        if i not in sementes_desenhadas:
            mask_tmp = np.zeros(roi_shape, dtype=np.uint8)
            cv2.drawContours(mask_tmp, [c_bruto], -1, 255, -1)
            mean_val = cv2.mean(roi_gray, mask=mask_tmp)[0]
            
            if mean_val < 130: 
                cv2.drawContours(mask_sementes, [c_bruto], -1, 255, -1)

    # 3. Watershed
    dist_transform = cv2.distanceTransform(mask_sementes, cv2.DIST_L2, 5)
    sure_fg = np.zeros(roi_shape, dtype=np.uint8)
    
    cnts_mask, _ = cv2.findContours(mask_sementes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts_mask:
        blob_mask = np.zeros(roi_shape, dtype=np.uint8)
        cv2.drawContours(blob_mask, [c], -1, 255, -1)
        _, max_val, _, _ = cv2.minMaxLoc(dist_transform, mask=blob_mask)
        _, fg_blob = cv2.threshold(dist_transform, 0.4 * max_val, 255, 0)
        fg_blob = cv2.bitwise_and(np.uint8(fg_blob), blob_mask)
        sure_fg = cv2.bitwise_or(sure_fg, fg_blob)

    sure_bg = cv2.dilate(mask_sementes, np.ones((3,3), np.uint8), iterations=2)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    mask_color = cv2.cvtColor(mask_sementes, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(mask_color, markers)

    # 4. Filtro Final de Expurgo
    final = []
    for label in np.unique(markers):
        if label == 0 or label == 1:
            continue

        seed_mask = np.zeros(roi_shape, dtype=np.uint8)
        seed_mask[markers == label] = 255

        cnts, _ = cv2.findContours(seed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue

        # c é o contorno CRU cortado pelo Watershed
        c = max(cnts, key=cv2.contourArea)
        area_raw = cv2.contourArea(c)
        
        # hull é o contorno "suavizado/embrulhado"
        hull = cv2.convexHull(c) 
        area_h = cv2.contourArea(hull)

        if area_h == 0:
            continue

        # --- A BALA DE PRATA: SOLIDEZ ---
        solidity = area_raw / float(area_h)
        
        # Sementes reais têm > 90% de solidez. 
        # Rastros de sombra do Watershed têm baixa solidez.
        if solidity < 0.85: 
            continue
        # --------------------------------

        xh, yh, wh, hh = cv2.boundingRect(hull)
        if (xh <= 3 or yh <= 3 or xh + wh >= rw - 3 or yh + hh >= rh - 3):
            continue

        perim_h = cv2.arcLength(hull, True)
        circ_h = (4 * np.pi * area_h / perim_h ** 2) if perim_h > 0 else 0
        ratio_h = max(wh, hh) / max(min(wh, hh), 1)

        if (MIN_SEED_AREA * 0.4 < area_h < MAX_SEED_AREA 
                and ratio_h < 2.5 
                and circ_h >= 0.55):
            final.append(hull)

    return final


# ── Classe principal ──────────────────────────────────────────────────────────

class ProcessadorImagem:

    # ── diagnósticos ──────────────────────────────────────────────────────────
    def _salvar_diagnosticos(self, gray, blurred, thresh, thresh_filled,
                             opening, sure_bg, dist_transform, sure_fg, unknown):
        pasta = "resultados/diagnostico"
        os.makedirs(pasta, exist_ok=True)
        cv2.imwrite(f"{pasta}/1_gray.jpg",          gray)
        cv2.imwrite(f"{pasta}/2_blurred.jpg",        blurred)
        cv2.imwrite(f"{pasta}/3_thresh.jpg",         thresh)
        cv2.imwrite(f"{pasta}/4_thresh_filled.jpg",  thresh_filled)
        cv2.imwrite(f"{pasta}/5_opening.jpg",        opening)
        cv2.imwrite(f"{pasta}/6_sure_bg.jpg",        sure_bg)
        dist_norm = cv2.normalize(dist_transform, None, 0, 255,
                                  cv2.NORM_MINMAX).astype(np.uint8)
        cv2.imwrite(f"{pasta}/7_dist_transform.jpg", dist_norm)
        cv2.imwrite(f"{pasta}/8_sure_fg.jpg",        sure_fg)
        cv2.imwrite(f"{pasta}/9_unknown.jpg",        unknown)

    # ── quadrado rosa de calibração ───────────────────────────────────────────
    def detectar_fator_escala(self, img, tamanho_real_cm=1.0):
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        m1 = cv2.inRange(hsv, np.array([140, 50,  80]), np.array([180, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([  0, 50,  80]), np.array([ 10, 255, 255]))
        mask = cv2.bitwise_or(m1, m2)
        k = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)

        os.makedirs("resultados/diagnostico", exist_ok=True)
        cv2.imwrite("resultados/diagnostico/0_mascara_rosa.jpg", mask)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            print("[Escala] Quadrado rosa não encontrado.")
            return None, None

        c = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(c)
        if area < 500:
            print(f"[Escala] Rosa pequeno ({area:.0f}px²), ignorado.")
            return None, None

        _, (ww, hh), _ = cv2.minAreaRect(c)
        if ww == 0 or hh == 0:
            return None, None
        if max(ww, hh) / min(ww, hh) > 1.5:
            print("[Escala] Rosa não quadrado, ignorado.")
            return None, None

        lado_px = (ww + hh) / 2
        px_por_cm = lado_px / tamanho_real_cm
        x, y, bw, bh = cv2.boundingRect(c)
        bbox = (x, y, bw, bh)
        print(f"[Escala] {lado_px:.1f}px → {px_por_cm:.2f} px/cm | bbox={bbox}")
        return px_por_cm, bbox

    def _contorno_dentro_bbox(self, contorno, bbox, margem=10):
        if bbox is None:
            return False
        x, y, bw, bh = bbox
        M = cv2.moments(contorno)
        if M["m00"] == 0:
            return False
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return ((x - margem) < cx < (x + bw + margem)
                and (y - margem) < cy < (y + bh + margem))

    # ── pipeline principal ────────────────────────────────────────────────────
    def obter_contornos(self, caminho_imagem):
        """
        Retorna (img_original, gray, thresh_clean, contornos, px_por_cm).
        Interface idêntica à versão original — api.py não muda.
        """
        img = cv2.imread(caminho_imagem)
        if img is None:
            raise FileNotFoundError(f"Imagem não encontrada: {caminho_imagem}")

        h, w = img.shape[:2]

        # 1. Calibração
        px_por_cm, bbox_rosa = self.detectar_fator_escala(img, tamanho_real_cm=1.0)

        # 2. Crop da borda de madeira (margem fixa)
        m = WOOD_MARGIN
        roi_img  = img[m:h-m, m:w-m]
        roi_gray = cv2.cvtColor(roi_img, cv2.COLOR_BGR2GRAY)
        roi_shape = roi_gray.shape  # (rh, rw)

        # 3. Passo 1 — localização por subtração de fundo
        diff = _estimar_fundo(roi_gray)
        seed_locs, thresh_roi = _localizar_sementes(diff, roi_shape)
        print(f"[Passo 1] {len(seed_locs)} sementes localizadas")

        # 4. Passo 2 — contornos Canny de precisão
        canny_cnts = _contornos_canny(roi_img)

        # 5. Casamento + refinamento
        contornos_roi = _casar_contornos(seed_locs, canny_cnts, roi_gray)
        print(f"[Passo 2] {len(contornos_roi)} sementes refinadas")

        # 6. Desloca contornos de volta para coordenadas da imagem original
        contornos = []
        for c in contornos_roi:
            c_orig = c.copy()
            c_orig[:, :, 0] += m   # X
            c_orig[:, :, 1] += m   # Y
            contornos.append(c_orig)

        # 7. Remove quadrado rosa
        contornos = [c for c in contornos
                     if not self._contorno_dentro_bbox(c, bbox_rosa)]

        # 8. Diagnóstico
        gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred   = cv2.GaussianBlur(gray_full, (7, 7), 0)

        # Máscara de diagnóstico = sementes aprovadas desenhadas sobre tela preta
        thresh_clean = np.zeros(gray_full.shape, dtype=np.uint8)
        cv2.drawContours(thresh_clean, contornos, -1, 255, -1)

        k_open        = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        thresh_filled = thresh_clean.copy()
        opening       = thresh_clean.copy()
        sure_bg       = cv2.dilate(thresh_clean, k_open, iterations=3)
        dist_t        = cv2.distanceTransform(thresh_clean, cv2.DIST_L2, 5)
        _, sure_fg_r  = cv2.threshold(dist_t, 0.5 * dist_t.max(), 255, 0)
        sure_fg       = np.uint8(sure_fg_r)
        unknown       = cv2.subtract(sure_bg, sure_fg)

        self._salvar_diagnosticos(
            gray_full, blurred, thresh_clean, thresh_filled,
            opening, sure_bg, dist_t, sure_fg, unknown
        )

        return img, gray_full, thresh_clean, contornos, px_por_cm


# ── teste via terminal ────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    caminho = sys.argv[1] if len(sys.argv) > 1 else None
    if not caminho:
        print("Uso: python processamento_imagem.py <imagem>")
        sys.exit(0)

    p = ProcessadorImagem()
    img, gray, thresh, contornos, px = p.obter_contornos(caminho)
    print(f"\nSementes: {len(contornos)} | px/cm: {px}")

    res = img.copy()
    for i, c in enumerate(contornos):
        cv2.drawContours(res, [c], -1, (0, 255, 0), 2)
        M = cv2.moments(c)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            cv2.putText(res, f"ID:{i+1}", (cx-20, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    cv2.imwrite("teste_resultado.jpg", res)
    print("Salvo: teste_resultado.jpg")