# Roteiro de Apresentação (Vídeo de até 10 minutos)

**Tempo total estimado:** cerca de 8 min 15 s (margem confortável abaixo do limite de 10 minutos, falando em ritmo natural).  
**Dica de gravação:** os slides são propositalmente visuais e com pouco texto. Enquanto fala, aponte com o mouse para a mancha, para o espectro da FFT e para o contorno verde na segmentação.

---

### Slide 1: Capa `[0:00 - 0:20]`
> "Fala pessoal, fala professor Lucas. Meu nome é Weslley Santiago e hoje vou apresentar meu projeto da terceira VA de Processamento de Imagens: um sistema de inspeção automática de superfícies usando a Classe 1 da base DAGM 2007."

---

### Slide 2: Roteiro `[0:20 - 0:40]`
> "Vou passar bem direto por seis pontos: a motivação, a base de dados, o fluxo do pipeline, cada etapa visual usando o mesmo par de imagens do começo ao fim, a otimização de parâmetros e os resultados finais."

---

### Slide 3: Motivação `[0:40 - 1:25]`
> "Na indústria, inspecionar peça por peça no olho para achar defeito de superfície cansa rápido e aumenta a chance de deixar falha passar.
>
> Olhando para a imagem da direita dá para ver por que esse problema é interessante. Em cima temos uma superfície limpa, a `Train_0971`. Embaixo temos a `Train_0729`, com a mancha marcada em vermelho. Repara que a mancha não é nem muito clara nem muito escura. O fundo normal é todo rugoso e texturizado, e bem ali na mancha essa textura some e fica lisa.
>
> A minha ideia foi resolver isso com visão computacional clássica, leve e explicável, implementando as etapas centrais direto em NumPy."

---

### Slide 4: Base de Dados `[1:25 - 2:15]`
> "Entre as bases sugeridas, escolhi a Classe 1 do DAGM 2007. A NEU não tem classe normal e a DTD é só de texturas genéricas. Já o DAGM Class 1 traz imagens de 512 por 512 em escala de cinza, com classe limpa, classe com defeito e máscara de referência para validar a segmentação.
>
> A Classe 1 tem mil imagens limpas e 150 com defeito. Para não ficar desbalanceado, montei o maior recorte equilibrado possível: todas as 150 defeituosas mais 150 limpas sorteadas com semente 42, fechando 300 imagens, divididas em 80 por cento treino e 20 por cento teste estratificado.
>
> Os 300 PNGs crus pesam uns 70 megas. Para manter o repositório leve, o código baixa a base pelo KaggleHub e guarda só dois arquivos Parquet que somam 147 kilobytes: o índice com as máscaras e a tabela de características. E as duas imagens que vamos acompanhar em todos os slides vêm do conjunto de teste."

---

### Slide 5: Arquitetura do Pipeline `[2:15 - 2:55]`
> "O pipeline tem seis etapas: pré-processamento com normalização e filtro Gaussiano, detecção de bordas com Sobel e Canny, análise na frequência com FFT 2D, segmentação com Otsu e morfologia, extração de características em Parquet e classificação com regras simples, distância mínima e k-NN.
>
> Seguindo a orientação da disciplina, escrevi do zero em NumPy o filtro Gaussiano separável, o Sobel, o filtro passa-alta na FFT, o Otsu, a distância mínima e o k-NN. O OpenCV entrou só para leitura de imagens, Canny comparativo, morfologia e contornos."

---

### Slide 6: Pré-processamento `[2:55 - 3:30]`
> "Na primeira etapa, normalizo as intensidades entre 0 e 255 e aplico um filtro Gaussiano 5 por 5 com sigma igual a 1.
>
> Um filtro maior, tipo 7 por 7, borra demais a textura normal e deixa o fundo parecido com a mancha. Também evitei equalização de histograma para não amplificar sombras nas bordas. Na última coluna, a diferença absoluta já mostra que em cima da mancha quase não sai ruído fino, porque ali a superfície já era lisa."

---

### Slide 7: Detecção de Bordas `[3:30 - 4:10]`
> "Na etapa de bordas, rodei Sobel 3 por 3 em NumPy e Canny com limiares 40 e 120.
>
> Como o fundo inteiro tem textura densa, tanto Sobel quanto Canny acendem bordas na peça toda, e a mancha aparece como um vazio escuro. Só que ela ocupa menos de 1 por cento da imagem, então a média global do Sobel dá praticamente igual nas duas classes, perto de 43. Isso prova que borda global sozinha não resolve e justifica ir para a frequência."

---

### Slide 8: Domínio da Frequência (FFT) `[4:10 - 5:05]`
> "Aqui está a virada do projeto. Aplico a FFT 2D, centralizo com fftshift e passo um filtro passa-alta Gaussiano com raio D0 igual a 50. Escolhi o Gaussiano em vez do ideal para evitar o efeito de ringing.
>
> Cortando abaixo de 50, a iluminação desigual some e sobra só a microtextura. Olha a quarta coluna na linha de baixo: a mancha vira um buraco completamente preto.
>
> Depois suavizo essa energia com um envelope Gaussiano 21 por 21 e aplico a negativa, 255 menos a imagem. Aquele buraco escuro vira o pico amarelo brilhante na última coluna."

---

### Slide 9: Segmentação e Morfologia `[5:05 - 5:55]`
> "Na segmentação, o Otsu puro sozinho divide até imagem limpa, porque sempre procura duas classes. Na superfície limpa de cima, ele deu limiar 25, o que pegaria ruído.
>
> Para corrigir isso, passei o mapa de anomalia para desvios-padrão abaixo da mediana, de 0 a 5 sigma, e coloquei um piso mínimo de 2,5 sigma junto com o Otsu. Depois fiz abertura 5 por 5 primeiro, para apagar pontinhos soltos, e fechamento 11 por 11 em seguida, para fechar a mancha.
>
> O resultado está na direita: zero pixels na imagem limpa e 2.464 pixels na imagem defeituosa, com o contorno verde bem no centro da elipse vermelha de referência."

---

### Slide 10: Extração de Características `[5:55 - 6:30]`
> "Rodando o pipeline nas 300 imagens, extraí 17 medidas cobrindo geometria, intensidade, bordas e frequência, salvas num Parquet de 39 kilobytes.
>
> Para evitar a maldição da dimensionalidade, selecionei só as 7 medidas que realmente separam as classes, com destaque para área, circularidade e pico Z-score da FFT. Nos gráficos dá para ver os pontos azuis de superfície normal quase todos no zero e os vermelhos bem separados lá em cima."

---

### Slide 11: Otimização de Parâmetros `[6:30 - 7:10]`
> "Na configuração inicial o k-NN já dava 96,67 por cento no 5-Fold. Como deixei todos os parâmetros configuráveis no topo de cada bloco, rodei uma busca em grade com 576 combinações variando D0, envelope, piso Z, morfologia e k.
>
> Com D0 igual a 50, envelope 21 e piso 2,5 sigma, o ruído nas imagens limpas despencou e o 5-Fold subiu para 99,33 por cento com desvio de 0,82 por cento, só 2 erros em 300 imagens. Em cinco sementes diferentes a média ficou em 99,13 por cento, confirmando estabilidade."

---

### Slide 12: Resultados Quantitativos `[7:10 - 7:45]`
> "No teste de 60 imagens, com padronização Z-score ajustada só no treino, a evolução ficou bem clara: regras simples deram 96,67 por cento, distância mínima deu 98,33 por cento com 100 por cento de precisão, e o k-NN com k igual a 5 bateu 100 por cento, exatamente igual ao scikit-learn.
>
> Como o teste tem 60 amostras, o número mais fiel de generalização é o 99,33 por cento do 5-Fold nas 300 imagens."

---

### Slide 13: Veredito Conclusivo `[7:45 - 8:05]`
> "Fechando com as mesmas duas imagens desde a Etapa 1: na `Train_0971`, nenhuma mancha detectada, como esperado; na `Train_0729`, mancha detectada exatamente dentro da marcação prévia conhecida."

---

### Slide 14: Encerramento `[8:05 - 8:25]`
> "No GitHub deixei o notebook, o arquivo único em Python que roda até isolado, o relatório em PDF com o tutorial de execução e os arquivos Parquet. Muito obrigado pela atenção, professor, e fico à disposição."
