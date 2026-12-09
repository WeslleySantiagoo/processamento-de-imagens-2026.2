# Projeto 3ªVA: Inspeção Automática de Superfícies (DAGM 2007 - Classe 1)

**Professor:** Lucas Fernando da Silva Cambuim  
**Aluno:** Weslley Santiago  
**Disciplina:** Processamento de Imagens (2026.2)  
**Curso:** Bacharelado em Sistemas de Informação (UFRPE)

---

## 1. Visão Geral e Resultados Principais

Sistema completo de inspeção visual automática de superfícies para diferenciar **superfícies normais (limpas)** de **superfícies com defeito (com mancha)** usando a **Classe 1 da base DAGM 2007** (`mhskjelvareid/dagm-2007-competition-dataset-optical-inspection`).

Todas as etapas centrais foram implementadas diretamente em **NumPy vetorizado** (normalização linear, filtro Gaussiano 2D separável, Sobel 3×3, FFT 2D com filtro passa-alta Gaussiano, limiarização global de Otsu, regras simples, distância mínima de protótipos e *k*-NN), utilizando OpenCV apenas para I/O, Canny comparativo, morfologia matemática e contornos.

| Métrica / Modelo | Desempenho |
| :--- | :---: |
| **Validação Cruzada *Stratified 5-Fold* (*k*-NN, 300 imagens)** | **99,33% ± 0,82%** (apenas 2 erros em 300) |
| **Média 5-Fold em 5 sementes (`42, 0, 7, 123, 2026`)** | **99,13%** |
| Regras Simples (teste, 60 imagens) | 96,67% |
| Distância Mínima (NumPy, teste) | 98,33% (100% precisão) |
| ***k*-NN (NumPy, `k=5`, teste)** | **100,00%** (idêntico ao `scikit-learn`) |

---

## 2. Entregáveis e Estrutura da Pasta

```text
Projeto/
├── inspecao_superficies_dagm.py            # Script Python único e autossuficiente (roda até isolado)
├── inspecao_superficies_dagm.ipynb         # Notebook interativo com todas as etapas e auditorias
├── Relatorio/
│   ├── relatorio_3va.tex                   # Código-fonte LaTeX do relatório técnico completo
│   └── relatorio_3va.pdf                   # Relatório técnico final em PDF (16 páginas)
├── Apresentacao/
│   ├── apresentacao_3va.pptx               # Slides minimalistas (Dark Theme, 14 slides)
│   └── roteiro_apresentacao.md             # Roteiro coloquial cronometrado (~8 min, limite 10 min)
├── Proposta projeto/
│   └── proposta_projeto_3va.tex            # Proposta atualizada da 3ªVA (LaTeX)
├── dados/
│   ├── dagm_class1_indice.parquet          # Índice balanceado (300 imagens) + máscaras ground truth (108 KB)
│   └── caracteristicas_dagm.parquet        # Tabela de 17 características extraídas (39 KB)
├── resultados/                             # 8 painéis visuais comparativos (Auditoria 1 a 8)
├── arquivo_leucograma/                     # Versão anterior arquivada (fora do escopo da 3ªVA)
└── README.md
```

---

## 3. Tutorial de Execução (Como Reproduzir os Resultados Idênticos)

### Opção A: Clonar o repositório completo
```bash
git clone https://github.com/WeslleySantiagoo/processamento-de-imagens-2026.2.git
cd processamento-de-imagens-2026.2
```

### Opção B: Baixar apenas a pasta `Projeto/` (`sparse-checkout`)
Permite obter somente o projeto final da 3ªVA sem baixar as atividades anteriores (LEC1 a LEC6):
```bash
git clone --filter=blob:none --no-checkout https://github.com/WeslleySantiagoo/processamento-de-imagens-2026.2.git
cd processamento-de-imagens-2026.2
git sparse-checkout init --cone
git sparse-checkout set Projeto
git checkout main -- Projeto requirements.txt
```

### Opção C: Execução totalmente isolada (apenas o arquivo `.py`)
O arquivo `Projeto/inspecao_superficies_dagm.py` resolve todos os caminhos a partir do próprio diretório. Mesmo copiado sozinho para uma pasta vazia (com as dependências instaladas), ele cria `dados/` e `resultados/`, baixa a Classe 1 do DAGM 2007 pelo `kagglehub` e gera exatamente os mesmos arquivos Parquet, painéis visuais e métricas.

### Instalação das dependências e execução
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Execução via arquivo único Python (salva todas as 8 auditorias e imprime métricas)
python3 Projeto/inspecao_superficies_dagm.py

# 2. Execução interativa via Jupyter Notebook
jupyter notebook Projeto/inspecao_superficies_dagm.ipynb

# 3. Execução headless do notebook via terminal
jupyter nbconvert --to notebook --execute Projeto/inspecao_superficies_dagm.ipynb --inplace
```

### Customização rápida via variáveis de ambiente
Todas as variáveis ajustáveis ficam no topo de cada bloco (e no topo do `.py`) com suporte a `os.getenv`:
```bash
# Trocar o par de imagens de teste acompanhado em todas as auditorias (0 a 29)
INDICE_IMG_NORMAL=3 INDICE_IMG_DEFEITO=9 python3 Projeto/inspecao_superficies_dagm.py

# Testar novos parâmetros de filtragem/segmentação forçando recálculo do Parquet
FORCAR_RECALCULO_FEATURES=1 D0_FFT=50.0 PISO_Z_SEGMENTACAO=2.5 python3 Projeto/inspecao_superficies_dagm.py

# Abrir janelas interativas do Matplotlib durante a execução do .py
EXIBIR_GRAFICOS=1 python3 Projeto/inspecao_superficies_dagm.py
```
