# Projeto 3ªVA: Inspeção Automática de Superfícies (DAGM 2007 - Class 1)
**Professor:** Lucas Fernando da Silva Cambuim  
**Aluno:** Weslley Santiago  
**Disciplina:** Processamento de Imagens (2026.2)  
**Curso:** Bacharelado em Sistemas de Informação (UFRPE)

---

## 1. Visão Geral
Este projeto implementa um sistema automático de inspeção visual de superfícies para diferenciar **superfícies normais** de **superfícies com defeito** na **Classe 1 do dataset DAGM 2007** (`mhskjelvareid/dagm-2007-competition-dataset-optical-inspection`).

O pipeline completo está reunido em um único notebook interativo ([inspecao_superficies_dagm.ipynb](inspecao_superficies_dagm.ipynb)), com auditorias visuais comparativas (antes e depois, normal vs. defeito) em cada transformação e implementação direta em NumPy das etapas centrais:

1. **Aquisição e Parquet:** download automático via `kagglehub`, recorte balanceado máximo da Class 1 (150 imagens normais + 150 defeituosas) e persistência compacta do índice e das máscaras *ground truth* em `dados/dagm_class1_indice.parquet`.
2. **Pré-processamento (NumPy):** normalização linear de intensidade para `[0, 255]` e filtro Gaussiano 2D separável.
3. **Detecção de Bordas (NumPy + OpenCV):** operador de Sobel implementado em NumPy puro e comparativo com Canny.
4. **Análise no Domínio da Frequência (NumPy):** FFT 2D (`np.fft.fft2` / `fftshift`) com filtro passa-alta Gaussiano e mapa negativo de déficit de alta frequência.
5. **Segmentação (NumPy + OpenCV):** limiarização global de Otsu em NumPy puro combinada com operações morfológicas (abertura e fechamento).
6. **Extração de Características e Parquet:** descritores geométricos, de intensidade, de bordas e espectrais salvos em `dados/caracteristicas_dagm.parquet`.
7. **Classificação e Avaliação (NumPy):** regras simples, distância mínima de protótipos e *k*-NN em NumPy puro (validado com *Stratified 5-Fold* e comparado ao `scikit-learn`).

---

## 2. Estrutura de Diretórios
```text
Projeto/
├── inspecao_superficies_dagm.ipynb   # Notebook completo com todo o pipeline e auditorias
├── dados/
│   ├── dagm_class1_indice.parquet    # Índice balanceado (300 imagens) + máscaras ground truth
│   └── caracteristicas_dagm.parquet  # Tabela colunar de características extraídas
├── resultados/
│   ├── auditoria_1_amostras_dagm.png
│   ├── auditoria_2_preprocessamento.png
│   ├── auditoria_3_bordas.png
│   ├── auditoria_4_frequencia_fft.png
│   ├── auditoria_5_segmentacao.png
│   ├── auditoria_6_caracteristicas.png
│   ├── auditoria_7_matriz_confusao.png
│   └── auditoria_8_predicoes_finais.png
├── Proposta projeto/
│   ├── proposta_projeto_3va.tex      # Proposta atualizada da 3ªVA
│   └── out/proposta_projeto_3va.pdf  # PDF compilado da proposta
├── arquivo_leucograma/               # Versão anterior arquivada
└── README.md
```

---

## 3. Como Executar os Experimentos

### 3.1. Ativação do Ambiente Virtual
Na raiz do repositório, ative o ambiente virtual e garanta as dependências instaladas:
```bash
source .venv/bin/activate
pip install -r requirements.txt
```

### 3.2. Execução Interativa (VS Code ou Jupyter)
Abra o arquivo `Projeto/inspecao_superficies_dagm.ipynb`, selecione o kernel `.venv (Python 3.13.3)` e execute todas as células em ordem (`Run All`).

Na primeira execução, o `kagglehub` baixa automaticamente o dataset DAGM 2007 para o cache local (`~/.cache/kagglehub/`). Nas execuções seguintes, o notebook reaproveita o cache e os arquivos `.parquet` em `Projeto/dados/`.

### 3.3. Execução via Terminal (Headless)
Para reexecutar todo o notebook e regenerar os painéis de auditoria em `Projeto/resultados/`:
```bash
.venv/bin/jupyter nbconvert --to notebook --execute Projeto/inspecao_superficies_dagm.ipynb --inplace
```
