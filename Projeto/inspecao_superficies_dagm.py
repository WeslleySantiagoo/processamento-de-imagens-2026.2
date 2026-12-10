#!/usr/bin/env python3
"""Sistema de Inspeção Automática de Superfícies (DAGM 2007 - Classe 1).

Script único e autossuficiente que replica integralmente o notebook
`inspecao_superficies_dagm.ipynb`, executando todas as etapas exigidas na 3ªVA:
  1. Aquisição via KaggleHub e persistência compacta em Parquet (recorte balanceado máximo)
  2. Pré-processamento (Normalização linear + Filtro Gaussiano 2D separável)
  3. Detecção de bordas (Sobel + comparativo com Canny)
  4. Análise no domínio da frequência (FFT 2D + Filtro Passa-Alta Gaussiano)
  5. Segmentação (Mapa Z-score + Otsu + Morfologia matemática)
  6. Extração de características e persistência em Parquet
  7. Classificação (Regras Simples, Distância Mínima e k-NN) e Avaliação

Uso básico:
    python Projeto/inspecao_superficies_dagm.py

Variáveis de ambiente opcionais (exemplos):
    INDICE_IMG_NORMAL=7 INDICE_IMG_DEFEITO=12 python Projeto/inspecao_superficies_dagm.py
    FORCAR_RECALCULO_FEATURES=1 D0_FFT=50.0 python Projeto/inspecao_superficies_dagm.py
    EXIBIR_GRAFICOS=0 python Projeto/inspecao_superficies_dagm.py  # modo sem janelas
"""

import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2
import kagglehub
import matplotlib

# Por padrão exibe os painéis durante a execução; defina EXIBIR_GRAFICOS=0 para apenas salvar sem abrir janelas
EXIBIR_GRAFICOS = os.getenv("EXIBIR_GRAFICOS", "1") == "1"
if not EXIBIR_GRAFICOS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier


# =====================================================================
# BLOCO 0: VARIÁVEIS AJUSTÁVEIS E CONFIGURAÇÕES GERAIS
# =====================================================================
# Imagens acompanhadas em TODAS as auditorias (índices 0 a 29 do conjunto de teste)
INDICE_IMG_NORMAL = int(os.getenv("INDICE_IMG_NORMAL", 7))
INDICE_IMG_DEFEITO = int(os.getenv("INDICE_IMG_DEFEITO", 12))

# Configurações gerais
SEED = int(os.getenv("SEED", 42))
DATASET_KAGGLE_ID = "mhskjelvareid/dagm-2007-competition-dataset-optical-inspection"
CLASSE_ALVO = "Class1"
PERCENTUAL_TREINO = float(os.getenv("PERCENTUAL_TREINO", 0.80))
NUM_FOLDS = int(os.getenv("NUM_FOLDS", 5))

# Etapa 2: Pré-processamento
GAUSS_PRE_TAMANHO = int(os.getenv("GAUSS_PRE_TAMANHO", 5))
GAUSS_PRE_SIGMA = float(os.getenv("GAUSS_PRE_SIGMA", 1.0))

# Etapa 3: Detecção de bordas
CANNY_LIMIAR_INF = int(os.getenv("CANNY_LIMIAR_INF", 40))
CANNY_LIMIAR_SUP = int(os.getenv("CANNY_LIMIAR_SUP", 120))

# Etapa 4: Domínio da frequência (FFT)
D0_FFT = float(os.getenv("D0_FFT", 50.0))
ENVELOPE_TAMANHO = int(os.getenv("ENVELOPE_TAMANHO", 21))
ENVELOPE_SIGMA = float(os.getenv("ENVELOPE_SIGMA", 5.0))

# Etapa 5: Segmentação e morfologia
PISO_Z_SEGMENTACAO = float(os.getenv("PISO_Z_SEGMENTACAO", 2.5))
Z_MAX_ESCALA = float(os.getenv("Z_MAX_ESCALA", 5.0))
MORF_ABERTURA_TAMANHO = int(os.getenv("MORF_ABERTURA_TAMANHO", 5))
MORF_FECHAMENTO_TAMANHO = int(os.getenv("MORF_FECHAMENTO_TAMANHO", 11))

# Etapa 6: Cache Parquet de características
FORCAR_RECALCULO_FEATURES = os.getenv("FORCAR_RECALCULO_FEATURES", "0") == "1"

# Etapa 7: Classificação
KNN_K = int(os.getenv("KNN_K", 5))
REGRA_AREA_MIN = float(os.getenv("REGRA_AREA_MIN", 700.0))
COLUNAS_SELECIONADAS = [
    "area_max",
    "perimetro",
    "circularidade",
    "pico_z_fft",
    "p99_z_fft",
    "desvio_energia_local",
    "razao_energia_alta",
]

# Caminhos relativos ao próprio arquivo .py (funciona mesmo executado de forma isolada)
RAIZ_PROJETO = Path(__file__).resolve().parent
PASTA_DADOS = RAIZ_PROJETO / "dados"
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados"
PASTA_DADOS.mkdir(parents=True, exist_ok=True)
PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

ARQ_INDICE_PARQUET = PASTA_DADOS / "dagm_class1_indice.parquet"
ARQ_FEATURES_PARQUET = PASTA_DADOS / "caracteristicas_dagm.parquet"

np.random.seed(SEED)
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titlesize"] = 10


# =====================================================================
# UTILITÁRIOS DE I/O E VISUALIZAÇÃO
# =====================================================================
def decodificar_png_bytes(dados_bytes):
    """Reconstrói imagem 2D em escala de cinza a partir de bytes PNG armazenados no Parquet."""
    if dados_bytes is None or len(dados_bytes) == 0:
        return None
    arr = np.frombuffer(dados_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)


def codificar_png_bytes(img_u8):
    """Codifica imagem uint8 para bytes PNG compactos para armazenamento em Parquet."""
    if img_u8 is None:
        return b""
    ok, buf = cv2.imencode(".png", img_u8)
    if not ok:
        raise RuntimeError("Falha ao codificar imagem para PNG.")
    return buf.tobytes()


def plotar_comparacao_etapa(
    linhas_imagens, titulos_colunas, titulos_linhas, titulo_geral, nome_arquivo, cmaps=None
):
    """Gera e salva painel comparativo (linhas = Limpa vs Com Mancha; colunas = antes/depois)."""
    n_lin = len(linhas_imagens)
    n_col = len(titulos_colunas)
    fig, eixos = plt.subplots(n_lin, n_col, figsize=(4.0 * n_col, 3.8 * n_lin))
    if n_lin == 1:
        eixos = np.expand_dims(eixos, axis=0)
    if n_col == 1:
        eixos = np.expand_dims(eixos, axis=1)

    for i in range(n_lin):
        for j in range(n_col):
            ax = eixos[i, j]
            img = linhas_imagens[i][j]
            cmap = "gray" if cmaps is None else cmaps[j]
            if img.ndim == 3:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap)
            if i == 0:
                ax.set_title(titulos_colunas[j], fontweight="bold")
            if j == 0:
                ax.set_ylabel(titulos_linhas[i], fontweight="bold", fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(titulo_geral, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    caminho_saida = PASTA_RESULTADOS / nome_arquivo
    plt.savefig(caminho_saida, bbox_inches="tight", dpi=140)
    if EXIBIR_GRAFICOS:
        plt.show()
    plt.close(fig)
    print(f"Painel salvo em: {caminho_saida}")


# =====================================================================
# ETAPA 1: AQUISIÇÃO DOS DADOS (KAGGLEHUB SELETIVO) E PARQUET
# =====================================================================
def caminho_cache_dagm_class1():
    """Retorna o diretório local da Class1 no cache do kagglehub."""
    return (
        Path.home()
        / ".cache/kagglehub/datasets"
        / DATASET_KAGGLE_ID
        / "versions/1/DAGM_KaggleUpload"
        / CLASSE_ALVO
    )


def baixar_arquivo_dagm(caminho_relativo):
    """Baixa sob demanda apenas um arquivo específico da Class1 via kagglehub."""
    destino = caminho_cache_dagm_class1() / caminho_relativo
    if destino.exists():
        return destino
    subpath = f"DAGM_KaggleUpload/{CLASSE_ALVO}/{caminho_relativo}"
    return Path(kagglehub.dataset_download(DATASET_KAGGLE_ID, path=subpath))


def baixar_lote_dagm(caminhos_relativos, max_workers=8):
    """Baixa em paralelo apenas os arquivos da Class1 que ainda não estão em cache."""
    base = caminho_cache_dagm_class1()
    faltantes = [c for c in caminhos_relativos if not (base / c).exists()]
    if not faltantes:
        return
    print(f"Baixando {len(faltantes)} arquivo(s) da {CLASSE_ALVO} via KaggleHub (download seletivo)...")
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(baixar_arquivo_dagm, faltantes))


def localizar_ou_baixar_dagm_class1():
    """Retorna a pasta local da Class1 sem baixar o dataset completo (~5 GB)."""
    return caminho_cache_dagm_class1()


def carregar_imagem_dagm(pasta_class1, row):
    """Lê a imagem 512x512 em escala de cinza, baixando-a sob demanda se necessário."""
    rel = f"{row['split_origem']}/{row['nome_arquivo']}"
    caminho = pasta_class1 / rel
    if not caminho.exists():
        caminho = baixar_arquivo_dagm(rel)
    img = cv2.imread(str(caminho), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Imagem não encontrada: {caminho}")
    return img


def construir_ou_carregar_indice_parquet(pasta_class1):
    """Cria (ou carrega) o Parquet leve com o maior recorte balanceado possível da Class 1."""
    if ARQ_INDICE_PARQUET.exists():
        df_existente = pd.read_parquet(ARQ_INDICE_PARQUET)
        tam_kb = ARQ_INDICE_PARQUET.stat().st_size / 1024
        print(f"Parquet carregado: {ARQ_INDICE_PARQUET.name} | {len(df_existente)} imagens | {tam_kb:.1f} KB")
        caminhos = [f"{r.split_origem}/{r.nome_arquivo}" for r in df_existente.itertuples(index=False)]
        baixar_lote_dagm(caminhos)
        return df_existente

    registros_normais, registros_defeito = [], []
    for split in ["Train", "Test"]:
        arq_labels = baixar_arquivo_dagm(f"{split}/Label/Labels.txt")
        linhas = [
            l.strip().split("\t")
            for l in arq_labels.read_text(encoding="utf-8").splitlines()[1:]
            if l.strip()
        ]
        for cols in linhas:
            tem_defeito = int(cols[1])
            nome_img = cols[2]
            nome_mask = cols[4] if len(cols) > 4 and cols[4] != "0" else ""
            item = {
                "id": f"{split}_{cols[0]}",
                "split_origem": split,
                "nome_arquivo": nome_img,
                "tem_defeito": tem_defeito,
                "classe": "Com Defeito" if tem_defeito == 1 else "Normal",
                "rel_mask": f"{split}/Label/{nome_mask}" if nome_mask else "",
            }
            (registros_defeito if tem_defeito == 1 else registros_normais).append(item)

    n_max = min(len(registros_normais), len(registros_defeito))
    rng = np.random.default_rng(SEED)
    idx_norm = sorted(rng.choice(len(registros_normais), size=n_max, replace=False))
    selecionados = [registros_normais[i] for i in idx_norm] + registros_defeito[:n_max]

    caminhos_para_baixar = [f"{it['split_origem']}/{it['nome_arquivo']}" for it in selecionados]
    caminhos_para_baixar += [it["rel_mask"] for it in selecionados if it["rel_mask"]]
    baixar_lote_dagm(caminhos_para_baixar)

    linhas_parquet = []
    for item in selecionados:
        arq_img = baixar_arquivo_dagm(f"{item['split_origem']}/{item['nome_arquivo']}")
        img = cv2.imread(str(arq_img), cv2.IMREAD_GRAYSCALE)
        if item["rel_mask"]:
            arq_mask = baixar_arquivo_dagm(item["rel_mask"])
            mk = (cv2.imread(str(arq_mask), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
        else:
            mk = np.zeros_like(img, dtype=np.uint8)
        linhas_parquet.append({
            "id": item["id"],
            "split_origem": item["split_origem"],
            "nome_arquivo": item["nome_arquivo"],
            "tem_defeito": item["tem_defeito"],
            "classe": item["classe"],
            "altura": int(img.shape[0]),
            "largura": int(img.shape[1]),
            "mask_png": codificar_png_bytes(mk),
        })

    df_out = pd.DataFrame(linhas_parquet)
    df_out.to_parquet(ARQ_INDICE_PARQUET, index=False, compression="zstd")
    tam_kb = ARQ_INDICE_PARQUET.stat().st_size / 1024
    print(f"Parquet gerado: {ARQ_INDICE_PARQUET.name} | {len(df_out)} imagens ({n_max} por classe) | {tam_kb:.1f} KB")
    return df_out


# =====================================================================
# ETAPA 2: PRÉ-PROCESSAMENTO (NORMALIZAÇÃO + FILTRO GAUSSIANO)
# =====================================================================
def normalizar_intensidade(img):
    """Alargamento linear de intensidade para [0, 255]."""
    img_f = img.astype(np.float32)
    v_min = float(img_f.min())
    v_max = float(img_f.max())
    if v_max - v_min < 1e-6:
        return np.zeros_like(img_f, dtype=np.float32)
    return (img_f - v_min) * (255.0 / (v_max - v_min))


def convolucao_1d_eixo(img_f, kernel_1d, eixo):
    """Convolução 1D vetorizada via padding por reflexão ao longo do eixo escolhido."""
    k = len(kernel_1d)
    r = k // 2
    pad_cfg = ((r, r), (0, 0)) if eixo == 0 else ((0, 0), (r, r))
    padded = np.pad(img_f, pad_cfg, mode="reflect")
    saida = np.zeros_like(img_f, dtype=np.float32)
    h, w = img_f.shape
    for idx, peso in enumerate(kernel_1d):
        if eixo == 0:
            saida += peso * padded[idx : idx + h, :]
        else:
            saida += peso * padded[:, idx : idx + w]
    return saida


def filtro_gaussiano(img, tamanho=5, sigma=1.0):
    """Filtro Gaussiano 2D separável."""
    r = tamanho // 2
    coords = np.arange(-r, r + 1, dtype=np.float32)
    k1d = np.exp(-(coords ** 2) / (2.0 * (sigma ** 2)))
    k1d /= k1d.sum()
    img_f = img.astype(np.float32)
    intermediaria = convolucao_1d_eixo(img_f, k1d, eixo=1)
    suavizada = convolucao_1d_eixo(intermediaria, k1d, eixo=0)
    return np.clip(suavizada, 0, 255).astype(np.float32)


def preprocessar_imagem(img_gray, tamanho=GAUSS_PRE_TAMANHO, sigma=GAUSS_PRE_SIGMA):
    """Pipeline completo da Etapa 2: normalização + suavização Gaussiana."""
    norm = normalizar_intensidade(img_gray)
    gauss = filtro_gaussiano(norm, tamanho=tamanho, sigma=sigma)
    return norm, gauss


# =====================================================================
# ETAPA 3: DETECÇÃO DE BORDAS (SOBEL + COMPARATIVO CANNY)
# =====================================================================
def convolucao_3x3(img_f, kernel):
    """Convolução 2D 3x3 vetorizada (com espelhamento 180 graus do kernel)."""
    k_flip = np.flip(kernel).astype(np.float32)
    padded = np.pad(img_f.astype(np.float32), ((1, 1), (1, 1)), mode="reflect")
    h, w = img_f.shape
    saida = np.zeros((h, w), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            peso = k_flip[dy, dx]
            if peso != 0:
                saida += peso * padded[dy : dy + h, dx : dx + w]
    return saida


def sobel(img_f):
    """Operador de Sobel."""
    kx = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    ky = kx.T
    gx = convolucao_3x3(img_f, kx)
    gy = convolucao_3x3(img_f, ky)
    magnitude = np.sqrt(gx ** 2 + gy ** 2)
    return gx, gy, magnitude


def detectar_bordas(img_pre, limiar_inf=CANNY_LIMIAR_INF, limiar_sup=CANNY_LIMIAR_SUP):
    """Executa Sobel e Canny (OpenCV) sobre a imagem pré-processada."""
    _, _, mag_sobel = sobel(img_pre)
    sobel_u8 = normalizar_intensidade(mag_sobel).astype(np.uint8)
    canny = cv2.Canny(img_pre.astype(np.uint8), threshold1=limiar_inf, threshold2=limiar_sup)
    return mag_sobel, sobel_u8, canny


# =====================================================================
# ETAPA 4: ANÁLISE NO DOMÍNIO DA FREQUÊNCIA (FFT 2D + PASSA-ALTA)
# =====================================================================
def filtro_passa_alta_fft(img_f, d0=D0_FFT, env_tam=ENVELOPE_TAMANHO, env_sigma=ENVELOPE_SIGMA):
    """Análise na frequência com FFT 2D e Filtro Passa-Alta Gaussiano."""
    h, w = img_f.shape
    F = np.fft.fft2(img_f.astype(np.float32))
    F_shift = np.fft.fftshift(F)

    u = np.arange(h) - h / 2.0
    v = np.arange(w) - w / 2.0
    V, U = np.meshgrid(v, u)
    D2 = U ** 2 + V ** 2
    H_alta = 1.0 - np.exp(-D2 / (2.0 * (d0 ** 2)))

    F_filtrado = F_shift * H_alta
    img_hp = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtrado))).astype(np.float32)

    espectro_orig = np.log1p(np.abs(F_shift)).astype(np.float32)
    espectro_filt = np.log1p(np.abs(F_filtrado)).astype(np.float32)

    energia_local = filtro_gaussiano(img_hp, tamanho=env_tam, sigma=env_sigma)
    energia_norm = normalizar_intensidade(energia_local)
    mapa_anomalia = 255.0 - energia_norm

    energia_total = float(np.sum(np.abs(F_shift) ** 2)) + 1e-8
    energia_alta = float(np.sum(np.abs(F_filtrado) ** 2))
    razao_alta = energia_alta / energia_total

    return {
        "espectro_orig": espectro_orig,
        "espectro_filt": espectro_filt,
        "img_hp": img_hp,
        "energia_local": energia_local,
        "mapa_anomalia": mapa_anomalia,
        "energia_alta": energia_alta,
        "razao_alta": razao_alta,
    }


# =====================================================================
# ETAPA 5: SEGMENTAÇÃO (OTSU + MORFOLOGIA MATEMÁTICA)
# =====================================================================
def otsu(img_u8):
    """Limiarização global de Otsu."""
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(np.float64)
    prob = hist / (hist.sum() + 1e-12)
    niveis = np.arange(256, dtype=np.float64)

    p1 = np.cumsum(prob)
    p2 = 1.0 - p1
    soma_acum = np.cumsum(prob * niveis)
    m_global = soma_acum[-1]

    m1 = np.divide(soma_acum, p1, out=np.zeros_like(soma_acum), where=p1 > 1e-12)
    m2 = np.divide(m_global - soma_acum, p2, out=np.zeros_like(soma_acum), where=p2 > 1e-12)
    sigma_b2 = p1 * ((m1 - m_global) ** 2) + p2 * ((m2 - m_global) ** 2)
    return int(np.argmax(sigma_b2))


def segmentar_defeito(
    fft_res,
    piso_z=PISO_Z_SEGMENTACAO,
    z_max=Z_MAX_ESCALA,
    tam_ab=MORF_ABERTURA_TAMANHO,
    tam_fe=MORF_FECHAMENTO_TAMANHO,
):
    """Segmenta a região defeituosa combinando mapa Z-score da FFT, Otsu e morfologia."""
    energia = fft_res["energia_local"]
    med = float(np.median(energia))
    desv = float(np.std(energia)) + 1e-6
    z_deficit = np.clip((med - energia) / desv, 0.0, z_max)
    mapa_u8 = np.clip((z_deficit / z_max) * 255.0, 0, 255).astype(np.uint8)

    t_otsu = otsu(mapa_u8)
    t_piso = int((piso_z / z_max) * 255.0)
    t_final = max(t_otsu, t_piso)

    mascara_otsu = (mapa_u8 >= t_final).astype(np.uint8) * 255
    k_abertura = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_ab, tam_ab))
    k_fechamento = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam_fe, tam_fe))
    mascara_aberta = cv2.morphologyEx(mascara_otsu, cv2.MORPH_OPEN, k_abertura)
    mascara_final = cv2.morphologyEx(mascara_aberta, cv2.MORPH_CLOSE, k_fechamento)

    return {
        "z_deficit": z_deficit,
        "mapa_u8": mapa_u8,
        "t_otsu": t_otsu,
        "t_final": t_final,
        "mascara_otsu": mascara_otsu,
        "mascara_final": mascara_final,
    }


def sobrepor_contornos(img_gray, mask_pred, mask_gt=None):
    """Desenha contorno predito em verde e referência ground truth em vermelho."""
    rgb = cv2.cvtColor(img_gray.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    if mask_gt is not None and mask_gt.max() > 0:
        c_gt, _ = cv2.findContours(mask_gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, c_gt, -1, (255, 50, 50), 2)
    if mask_pred.max() > 0:
        c_pr, _ = cv2.findContours(mask_pred, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb, c_pr, -1, (40, 235, 90), 2)
    return rgb


# =====================================================================
# ETAPA 6: EXTRAÇÃO DE CARACTERÍSTICAS
# =====================================================================
def extrair_caracteristicas_imagem(img_gray):
    """Executa Etapas 2-5 e extrai o vetor completo de 17 características da superfície."""
    _, img_pre = preprocessar_imagem(img_gray)
    mag_sobel, _, canny = detectar_bordas(img_pre)
    fft_res = filtro_passa_alta_fft(img_pre)
    seg_res = segmentar_defeito(fft_res)

    mask = seg_res["mascara_final"]
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    area_total = float(np.sum(mask > 0))
    num_comp = len(contornos)
    if num_comp > 0:
        maior = max(contornos, key=cv2.contourArea)
        area_max = float(cv2.contourArea(maior))
        perimetro = float(cv2.arcLength(maior, True))
        circularidade = float((4.0 * np.pi * area_max) / (perimetro ** 2 + 1e-6))
        _, _, bw, bh = cv2.boundingRect(maior)
        razao_aspecto = float(bw / (bh + 1e-6))
    else:
        area_max, perimetro, circularidade, razao_aspecto = 0.0, 0.0, 0.0, 0.0

    img_u8 = np.clip(img_pre, 0, 255).astype(np.uint8)
    media_int = float(np.mean(img_pre))
    desvio_int = float(np.std(img_pre))
    suavidade_r = float(1.0 - 1.0 / (1.0 + (desvio_int ** 2) / (255.0 ** 2)))
    hist = np.bincount(img_u8.ravel(), minlength=256).astype(np.float64)
    p = hist / (hist.sum() + 1e-12)
    p_nz = p[p > 0]
    entropia = float(-np.sum(p_nz * np.log2(p_nz)))

    sobel_medio = float(np.mean(mag_sobel))
    sobel_p95 = float(np.percentile(mag_sobel, 95))
    densidade_canny = float(np.mean(canny > 0))

    z_map = seg_res["z_deficit"]
    pico_z_fft = float(np.max(z_map))
    p99_z_fft = float(np.percentile(z_map, 99.5))
    desvio_energia_local = float(np.std(fft_res["energia_local"]))
    razao_energia_alta = float(fft_res["razao_alta"])

    return {
        "area_max": area_max,
        "area_total": area_total,
        "perimetro": perimetro,
        "circularidade": circularidade,
        "razao_aspecto": razao_aspecto,
        "num_componentes": num_comp,
        "media_int": media_int,
        "desvio_int": desvio_int,
        "suavidade_r": suavidade_r,
        "entropia": entropia,
        "sobel_medio": sobel_medio,
        "sobel_p95": sobel_p95,
        "densidade_canny": densidade_canny,
        "razao_energia_alta": razao_energia_alta,
        "pico_z_fft": pico_z_fft,
        "p99_z_fft": p99_z_fft,
        "desvio_energia_local": desvio_energia_local,
    }


# =====================================================================
# ETAPA 7: CLASSIFICADORES
# =====================================================================
def classificar_regras_simples(df_tr, df_te):
    """Regra simples calibrada no treino: limiar médio de pico_z_fft ou área mínima."""
    med_z_norm = df_tr[df_tr["tem_defeito"] == 0]["pico_z_fft"].median()
    med_z_def = df_tr[df_tr["tem_defeito"] == 1]["pico_z_fft"].median()
    limiar_z = 0.5 * (med_z_norm + med_z_def)
    pred = ((df_te["pico_z_fft"] >= limiar_z) | (df_te["area_max"] >= REGRA_AREA_MIN)).astype(np.int64).to_numpy()
    return pred, limiar_z


def classificar_distancia_minima(X_tr, y_tr, X_te):
    """Classificador de Distância Mínima de Protótipos."""
    classes = np.unique(y_tr)
    prototipos = np.array([X_tr[y_tr == c].mean(axis=0) for c in classes])
    dists = np.linalg.norm(X_te[:, None, :] - prototipos[None, :, :], axis=2)
    return classes[np.argmin(dists, axis=1)]


def classificar_knn(X_tr, y_tr, X_te, k=KNN_K):
    """Classificador k-NN usando distância Euclidiana."""
    dists = np.linalg.norm(X_te[:, None, :] - X_tr[None, :, :], axis=2)
    vizinhos = np.argpartition(dists, kth=k, axis=1)[:, :k]
    votos = y_tr[vizinhos]
    return (votos.mean(axis=1) >= 0.5).astype(np.int64)


def montar_veredito(tem_defeito_real, pred_modelo):
    if tem_defeito_real == 0 and pred_modelo == 0:
        return "Não detectou mancha: esperado (superfície limpa)", "#1b7a3d"
    if tem_defeito_real == 0 and pred_modelo == 1:
        return "Detectou mancha: inesperado (falso positivo)", "#c0392b"
    if tem_defeito_real == 1 and pred_modelo == 1:
        return "Detectou mancha: esperado (mancha prévia conhecida)", "#1b7a3d"
    return "Não detectou mancha: inesperado (falso negativo)", "#c0392b"


# =====================================================================
# EXECUÇÃO COMPLETA DO PIPELINE (ETAPAS 1 A 7)
# =====================================================================
def executar_pipeline():
    print("=" * 72)
    print("  SISTEMA DE INSPEÇÃO AUTOMÁTICA DE SUPERFÍCIES (DAGM 2007 - CLASS 1)")
    print("=" * 72)
    print(f"Pasta do projeto : {RAIZ_PROJETO}")
    print(f"Imagens de ref.  : INDICE_IMG_NORMAL={INDICE_IMG_NORMAL} | INDICE_IMG_DEFEITO={INDICE_IMG_DEFEITO}")

    # --- ETAPA 1 ---
    print("\n[Etapa 1] Aquisição dos dados e Parquet...")
    pasta_class1 = localizar_ou_baixar_dagm_class1()
    df_dataset = construir_ou_carregar_indice_parquet(pasta_class1)
    print(df_dataset["classe"].value_counts().to_string())

    idx_all = np.arange(len(df_dataset))
    idx_train, idx_test = train_test_split(
        idx_all,
        test_size=(1.0 - PERCENTUAL_TREINO),
        stratify=df_dataset["tem_defeito"].to_numpy(),
        random_state=SEED,
    )

    df_teste_ref = df_dataset.iloc[idx_test].reset_index(drop=True)
    normais_teste = df_teste_ref[df_teste_ref["tem_defeito"] == 0].reset_index(drop=True)
    defeitos_teste = df_teste_ref[df_teste_ref["tem_defeito"] == 1].reset_index(drop=True)

    row_normal = normais_teste.iloc[INDICE_IMG_NORMAL % len(normais_teste)]
    row_defeito = defeitos_teste.iloc[INDICE_IMG_DEFEITO % len(defeitos_teste)]
    img_ref_normal = carregar_imagem_dagm(pasta_class1, row_normal)
    img_ref_defeito = carregar_imagem_dagm(pasta_class1, row_defeito)
    mask_ref_defeito = decodificar_png_bytes(row_defeito["mask_png"])

    label_norm = f"Superfície Limpa\n({row_normal['id']})"
    label_def = f"Com Mancha\n({row_defeito['id']})"
    print(f"Imagens acompanhadas -> Limpa: {row_normal['id']} | Com Mancha: {row_defeito['id']}")

    # Auditoria 1
    rgb_norm_ref = cv2.cvtColor(img_ref_normal, cv2.COLOR_GRAY2RGB)
    rgb_def_gt = cv2.cvtColor(img_ref_defeito, cv2.COLOR_GRAY2RGB)
    contornos_gt, _ = cv2.findContours(mask_ref_defeito, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(rgb_def_gt, contornos_gt, -1, (255, 45, 45), 2)
    plotar_comparacao_etapa(
        linhas_imagens=[[img_ref_normal, rgb_norm_ref], [img_ref_defeito, rgb_def_gt]],
        titulos_colunas=["Imagem Original", "Marcação de Referência (Mancha)"],
        titulos_linhas=[label_norm, label_def],
        titulo_geral="Auditoria Visual 1: Imagens de Referência (DAGM 2007 - Class 1)",
        nome_arquivo="auditoria_1_amostras_dagm.png",
        cmaps=["gray", None],
    )

    # --- ETAPA 2 ---
    print("\n[Etapa 2] Pré-processamento (Normalização + Filtro Gaussiano)...")
    norm_n, pre_n = preprocessar_imagem(img_ref_normal)
    norm_d, pre_d = preprocessar_imagem(img_ref_defeito)
    plotar_comparacao_etapa(
        linhas_imagens=[
            [img_ref_normal, norm_n, pre_n, np.abs(norm_n - pre_n)],
            [img_ref_defeito, norm_d, pre_d, np.abs(norm_d - pre_d)],
        ],
        titulos_colunas=["Original", "Normalizada", "Filtro Gaussiano", "Diferença Absoluta"],
        titulos_linhas=[label_norm, label_def],
        titulo_geral="Auditoria Visual 2: Pré-processamento (Normalização e Filtro Gaussiano)",
        nome_arquivo="auditoria_2_preprocessamento.png",
        cmaps=["gray", "gray", "gray", "inferno"],
    )

    # --- ETAPA 3 ---
    print("\n[Etapa 3] Detecção de Bordas (Sobel + Canny)...")
    _, sobel_n, canny_n = detectar_bordas(pre_n)
    _, sobel_d, canny_d = detectar_bordas(pre_d)
    plotar_comparacao_etapa(
        linhas_imagens=[[pre_n, sobel_n, canny_n], [pre_d, sobel_d, canny_d]],
        titulos_colunas=["Pré-processada", "Bordas (Sobel)", "Bordas (Canny)"],
        titulos_linhas=[label_norm, label_def],
        titulo_geral="Auditoria Visual 3: Detecção de Bordas (Sobel e Canny)",
        nome_arquivo="auditoria_3_bordas.png",
        cmaps=["gray", "magma", "gray"],
    )

    # --- ETAPA 4 ---
    print("\n[Etapa 4] Análise no Domínio da Frequência (FFT 2D + Passa-Alta)...")
    fft_n = filtro_passa_alta_fft(pre_n)
    fft_d = filtro_passa_alta_fft(pre_d)
    plotar_comparacao_etapa(
        linhas_imagens=[
            [pre_n, fft_n["espectro_orig"], fft_n["espectro_filt"], fft_n["img_hp"], fft_n["mapa_anomalia"]],
            [pre_d, fft_d["espectro_orig"], fft_d["espectro_filt"], fft_d["img_hp"], fft_d["mapa_anomalia"]],
        ],
        titulos_colunas=[
            "Pré-processada",
            "Espectro de Fourier",
            "Espectro Passa-Alta",
            "Reconstruída",
            "Mapa de Anomalia",
        ],
        titulos_linhas=[label_norm, label_def],
        titulo_geral=f"Auditoria Visual 4: Análise no Domínio da Frequência (D0={int(D0_FFT)})",
        nome_arquivo="auditoria_4_frequencia_fft.png",
        cmaps=["gray", "viridis", "viridis", "gray", "inferno"],
    )

    # --- ETAPA 5 ---
    print("\n[Etapa 5] Segmentação (Otsu + Morfologia Matemática)...")
    seg_n = segmentar_defeito(fft_n)
    seg_d = segmentar_defeito(fft_d)
    print(f"Normal  -> T_otsu={seg_n['t_otsu']}, T_final={seg_n['t_final']}, pixels={int((seg_n['mascara_final'] > 0).sum())}")
    print(f"Defeito -> T_otsu={seg_d['t_otsu']}, T_final={seg_d['t_final']}, pixels={int((seg_d['mascara_final'] > 0).sum())}")

    ov_n = sobrepor_contornos(img_ref_normal, seg_n["mascara_final"])
    ov_d = sobrepor_contornos(img_ref_defeito, seg_d["mascara_final"], mask_ref_defeito)
    plotar_comparacao_etapa(
        linhas_imagens=[
            [img_ref_normal, seg_n["mapa_u8"], seg_n["mascara_otsu"], seg_n["mascara_final"], ov_n],
            [img_ref_defeito, seg_d["mapa_u8"], seg_d["mascara_otsu"], seg_d["mascara_final"], ov_d],
        ],
        titulos_colunas=[
            "Original",
            "Mapa de Anomalia",
            "Limiarização (Otsu)",
            "Pós-Morfologia",
            "Detectado (Verde) vs. Referência (Verm.)",
        ],
        titulos_linhas=[label_norm, label_def],
        titulo_geral="Auditoria Visual 5: Segmentação (Otsu e Morfologia Matemática)",
        nome_arquivo="auditoria_5_segmentacao.png",
        cmaps=["gray", "inferno", "gray", "gray", None],
    )

    # --- ETAPA 6 ---
    print("\n[Etapa 6] Extração de Características e Persistência em Parquet...")
    if ARQ_FEATURES_PARQUET.exists() and not FORCAR_RECALCULO_FEATURES:
        df_features = pd.read_parquet(ARQ_FEATURES_PARQUET)
        print(f"Características carregadas do Parquet: {ARQ_FEATURES_PARQUET.name} ({df_features.shape})")
    else:
        registros = []
        for _, row in df_dataset.iterrows():
            img = carregar_imagem_dagm(pasta_class1, row)
            feats = extrair_caracteristicas_imagem(img)
            feats["id"] = row["id"]
            feats["split_origem"] = row["split_origem"]
            feats["tem_defeito"] = int(row["tem_defeito"])
            feats["classe"] = row["classe"]
            registros.append(feats)
        df_features = pd.DataFrame(registros)
        df_features.to_parquet(ARQ_FEATURES_PARQUET, index=False, compression="zstd")
        tam_kb = ARQ_FEATURES_PARQUET.stat().st_size / 1024
        print(f"Características salvas em Parquet: {ARQ_FEATURES_PARQUET.name} | {df_features.shape} | {tam_kb:.1f} KB")

    print(
        df_features.groupby("classe")[
            ["area_max", "pico_z_fft", "p99_z_fft", "circularidade", "sobel_medio"]
        ]
        .mean()
        .round(4)
        .to_string()
    )

    # Auditoria 6
    fig6, eixos6 = plt.subplots(1, 3, figsize=(15, 4.5))
    norm_df = df_features[df_features["tem_defeito"] == 0]
    def_df = df_features[df_features["tem_defeito"] == 1]

    eixos6[0].boxplot([norm_df["pico_z_fft"], def_df["pico_z_fft"]], tick_labels=["Normal", "Com Defeito"])
    eixos6[0].set_title("Pico de Anomalia (FFT)", fontweight="bold")
    eixos6[0].set_ylabel("Desvios-padrão (σ)")
    eixos6[0].grid(alpha=0.3)

    eixos6[1].boxplot([norm_df["area_max"], def_df["area_max"]], tick_labels=["Normal", "Com Defeito"])
    eixos6[1].set_title("Área da Maior Região Segmentada", fontweight="bold")
    eixos6[1].set_ylabel("Pixels")
    eixos6[1].grid(alpha=0.3)

    eixos6[2].scatter(norm_df["pico_z_fft"], norm_df["area_max"], alpha=0.65, label="Normal", color="steelblue", edgecolors="white", s=45)
    eixos6[2].scatter(def_df["pico_z_fft"], def_df["area_max"], alpha=0.70, label="Com Defeito", color="crimson", edgecolors="white", s=45)
    eixos6[2].set_title("Dispersão: Frequência vs Geometria", fontweight="bold")
    eixos6[2].set_xlabel("Pico de Anomalia (σ)")
    eixos6[2].set_ylabel("Área Segmentada (px)")
    eixos6[2].legend()
    eixos6[2].grid(alpha=0.3)

    fig6.suptitle("Auditoria Visual 6: Separabilidade das Características (Normal vs Com Defeito)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    caminho_f6 = PASTA_RESULTADOS / "auditoria_6_caracteristicas.png"
    plt.savefig(caminho_f6, bbox_inches="tight", dpi=140)
    if EXIBIR_GRAFICOS:
        plt.show()
    plt.close(fig6)
    print(f"Painel salvo em: {caminho_f6}")

    # --- ETAPA 7 ---
    print("\n[Etapa 7] Classificação Binária e Avaliação...")
    X_all = df_features[COLUNAS_SELECIONADAS].to_numpy(dtype=np.float64)
    y_all = df_features["tem_defeito"].to_numpy(dtype=np.int64)

    X_train_raw, X_test_raw = X_all[idx_train], X_all[idx_test]
    y_train, y_test = y_all[idx_train], y_all[idx_test]

    media_tr = X_train_raw.mean(axis=0)
    desvio_tr = X_train_raw.std(axis=0) + 1e-8
    X_train = (X_train_raw - media_tr) / desvio_tr
    X_test = (X_test_raw - media_tr) / desvio_tr

    skf = StratifiedKFold(n_splits=NUM_FOLDS, shuffle=True, random_state=SEED)
    accs_cv = []
    for tr_i, va_i in skf.split(X_all, y_all):
        m_cv = X_all[tr_i].mean(axis=0)
        s_cv = X_all[tr_i].std(axis=0) + 1e-8
        p_va = classificar_knn((X_all[tr_i] - m_cv) / s_cv, y_all[tr_i], (X_all[va_i] - m_cv) / s_cv, k=KNN_K)
        accs_cv.append(accuracy_score(y_all[va_i], p_va))

    print(f"Validação Cruzada {NUM_FOLDS}-Fold (k-NN, k={KNN_K}): {np.mean(accs_cv)*100:.2f}% +/- {np.std(accs_cv)*100:.2f}%")

    pred_regras, limiar_z_cal = classificar_regras_simples(df_features.iloc[idx_train], df_features.iloc[idx_test])
    pred_dist_min = classificar_distancia_minima(X_train, y_train, X_test)
    pred_knn = classificar_knn(X_train, y_train, X_test, k=KNN_K)

    knn_sk = KNeighborsClassifier(n_neighbors=KNN_K)
    knn_sk.fit(X_train, y_train)
    pred_knn_sk = knn_sk.predict(X_test)

    modelos = {
        f"Regras Simples (Z>={limiar_z_cal:.2f})": pred_regras,
        "Distância Mínima": pred_dist_min,
        f"k-NN (k={KNN_K})": pred_knn,
        f"k-NN (scikit-learn, k={KNN_K})": pred_knn_sk,
    }
    tabela_metricas = [
        {
            "Modelo": nome,
            "Acurácia (%)": round(accuracy_score(y_test, pred) * 100, 2),
            "Precisão (%)": round(precision_score(y_test, pred) * 100, 2),
            "Revocação (%)": round(recall_score(y_test, pred) * 100, 2),
            "F1-Score (%)": round(f1_score(y_test, pred) * 100, 2),
        }
        for nome, pred in modelos.items()
    ]
    df_metricas = pd.DataFrame(tabela_metricas)
    print("\n" + df_metricas.to_string(index=False))
    print("\nRelatório detalhado (k-NN, conjunto de teste):")
    print(classification_report(y_test, pred_knn, target_names=["Normal", "Com Defeito"]))

    # Auditoria 7
    df_plot = df_metricas.iloc[:3].copy().reset_index(drop=True)
    nomes_limpos = ["Regras Simples", "Distância Mínima", f"k-NN (k={KNN_K})"]
    fig7, ax7 = plt.subplots(figsize=(9.5, 5))
    x_pos = np.arange(len(nomes_limpos))
    larg = 0.20

    b1 = ax7.bar(x_pos - 1.5 * larg, df_plot["Acurácia (%)"], larg, label="Acurácia", color="#3b7ea1")
    b2 = ax7.bar(x_pos - 0.5 * larg, df_plot["Precisão (%)"], larg, label="Precisão", color="#4ea874")
    b3 = ax7.bar(x_pos + 0.5 * larg, df_plot["Revocação (%)"], larg, label="Revocação", color="#e08e45")
    b4 = ax7.bar(x_pos + 1.5 * larg, df_plot["F1-Score (%)"], larg, label="F1-Score", color="#6c5b7b")
    for barras in [b1, b2, b3, b4]:
        for bar in barras:
            h = bar.get_height()
            ax7.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    ax7.set_xticks(x_pos)
    ax7.set_xticklabels(nomes_limpos, fontweight="bold")
    ax7.set_ylim(0, 112)
    ax7.set_ylabel("Desempenho (%)", fontweight="bold")
    ax7.set_title(
        f"Auditoria Visual 7: Desempenho dos Classificadores (Validação Cruzada 5-Fold: {np.mean(accs_cv)*100:.2f}%)",
        fontsize=12,
        fontweight="bold",
    )
    ax7.legend(loc="lower right", ncol=4)
    ax7.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    caminho_f7 = PASTA_RESULTADOS / "auditoria_7_matriz_confusao.png"
    plt.savefig(caminho_f7, bbox_inches="tight", dpi=140)
    if EXIBIR_GRAFICOS:
        plt.show()
    plt.close(fig7)
    print(f"Painel salvo em: {caminho_f7}")

    # Auditoria 8
    df_teste_vis = df_dataset.iloc[idx_test].copy().reset_index(drop=True)
    df_teste_vis["pred"] = pred_knn
    res_norm = df_teste_vis[df_teste_vis["id"] == row_normal["id"]].iloc[0]
    res_def = df_teste_vis[df_teste_vis["id"] == row_defeito["id"]].iloc[0]
    txt_n, cor_n = montar_veredito(int(res_norm["tem_defeito"]), int(res_norm["pred"]))
    txt_d, cor_d = montar_veredito(int(res_def["tem_defeito"]), int(res_def["pred"]))

    fig8, eixos8 = plt.subplots(2, 2, figsize=(10.5, 9.2))
    eixos8[0, 0].imshow(img_ref_normal, cmap="gray")
    eixos8[0, 0].set_title("Imagem Original", fontweight="bold")
    eixos8[0, 0].set_ylabel(label_norm, fontweight="bold", fontsize=10)
    eixos8[0, 1].imshow(ov_n)
    eixos8[0, 1].set_title(txt_n, fontweight="bold", color=cor_n, fontsize=10.5)

    eixos8[1, 0].imshow(img_ref_defeito, cmap="gray")
    eixos8[1, 0].set_title("Imagem Original", fontweight="bold")
    eixos8[1, 0].set_ylabel(label_def, fontweight="bold", fontsize=10)
    eixos8[1, 1].imshow(ov_d)
    eixos8[1, 1].set_title(txt_d, fontweight="bold", color=cor_d, fontsize=10.5)

    for ax in eixos8.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig8.suptitle(
        "Auditoria Visual 8: Veredito Conclusivo (Verde = Detectado | Vermelho = Referência)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    caminho_f8 = PASTA_RESULTADOS / "auditoria_8_predicoes_finais.png"
    plt.savefig(caminho_f8, bbox_inches="tight", dpi=140)
    if EXIBIR_GRAFICOS:
        plt.show()
    plt.close(fig8)
    print(f"Limpa ({row_normal['id']})  -> {txt_n}")
    print(f"Mancha ({row_defeito['id']}) -> {txt_d}")
    print(f"Painel salvo em: {caminho_f8}")


if __name__ == "__main__":
    executar_pipeline()
