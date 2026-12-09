# Processamento de Imagens (2026.2)

Repositório da disciplina de **Processamento de Imagens** (Bacharelado em Sistemas de Informação, UFRPE — Prof. Lucas Fernando da Silva Cambuim), reunindo as **Listas Extra Classe (LEC 1 a 6)** e o **Projeto Final da 3ªVA**.

## Estrutura do Repositório

| Pasta | Conteúdo principal |
| :--- | :--- |
| [`Projeto/`](./Projeto/) | **Projeto Final (3ªVA):** Sistema de Inspeção Automática de Superfícies (DAGM 2007 - Classe 1), contendo script único `.py`, notebook `.ipynb`, relatório em LaTeX/PDF, slides `.pptx`, roteiro de apresentação, arquivos Parquet e auditorias visuais. |
| `Atividade Extra Classe 1/` | Exercícios introdutórios de NumPy com vetores e matrizes. |
| `Atividade Extra Classe 2/` | Transformações de intensidade, gama, limiar, planos de bits, mosaico e combinação de imagens. |
| `Atividade Extra Classe 3/` | Rotação, ampliação, filtragem espacial, esboço a lápis e Laplaciano. |
| `Atividade Extra Classe 4/` | Transformada de Fourier, filtros passa-baixa, passa-alta e gaussiano no domínio da frequência. |
| `Atividade Extra Classe 5/` | Histogramas, equalização e operações morfológicas em imagens binárias. |
| `Atividade Extra Classe 6/` | Processamento de cores (RGB/HSI), segmentação cromática e equalização em cores. |
| `Entregas/` | Pacotes `.zip` das entregas das atividades extra classe. |

---

## Projeto Final da Disciplina (3ªVA)

- **Tema:** Sistema de Inspeção Automática de Superfícies para Detecção de Defeitos na Base DAGM 2007 (Classe 1).
- **Código fonte unificado:** [`Projeto/inspecao_superficies_dagm.py`](./Projeto/inspecao_superficies_dagm.py) e [`Projeto/inspecao_superficies_dagm.ipynb`](./Projeto/inspecao_superficies_dagm.ipynb).
- **Relatório Técnico Final (PDF):** [`Projeto/Relatorio/relatorio_3va.pdf`](./Projeto/Relatorio/relatorio_3va.pdf) (fonte em [`relatorio_3va.tex`](./Projeto/Relatorio/relatorio_3va.tex)).
- **Apresentação (Slides + Roteiro):** [`Projeto/Apresentacao/apresentacao_3va.pptx`](./Projeto/Apresentacao/apresentacao_3va.pptx) e [`Projeto/Apresentacao/roteiro_apresentacao.md`](./Projeto/Apresentacao/roteiro_apresentacao.md).
- **Resultados principais:** **99,33% ± 0,82%** na validação cruzada *Stratified 5-Fold* (300 imagens balanceadas), média de **99,13%** em 5 sementes distintas e **100,00%** no conjunto de teste (60 imagens) com *k*-NN implementado em NumPy puro.
- **Tutorial detalhado (clone completo, `sparse-checkout` ou execução isolada):** veja [`Projeto/README.md`](./Projeto/README.md).

---

## Como Executar Rapidamente

### 1. Configurar o ambiente virtual
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar o Projeto Final (3ªVA)
```bash
python3 Projeto/inspecao_superficies_dagm.py
```

### 3. Executar qualquer Atividade Extra Classe (LEC)
```bash
python3 "Atividade Extra Classe 5/Q7.py"
```
Cada script de atividade é independente, lê suas imagens na respectiva pasta e salva a prévia processada em `resultados/`.
