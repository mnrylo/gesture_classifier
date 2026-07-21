# Classificação personalizada de ingestão

Experimento isolado que consome `results_dict.json` produzido pelo
pós-processamento existente. Nenhum arquivo do pipeline anterior é alterado.

Modelos:

- regressão logística regularizada sobre contagens, proporções, presença,
  duração em bins e transições dos gestos;
- DTW categórico com classificação k-NN ponderada pela distância.

O campo `ingestion` e a pontuação do detector atual não são usados. Entram
somente o alvo confirmado (`target`) e a sequência Viterbi (`windows`).

## Avaliação

Execute a partir da raiz do projeto:

```bash
python -m experiments.personalized_ingestion.evaluate \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01
```

Cada arquivo inteiro pertence a apenas um fold. Os resultados são gravados em
`experiments/personalized_ingestion/results/`.

## Visualização dos atributos e aprendizado gradual

```bash
python -m experiments.personalized_ingestion.visualize \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01
```

São produzidos:

- mapa de calor dos atributos por episódio;
- boxplots dos atributos com maior diferença padronizada entre classes;
- ranking completo dos atributos em CSV;
- evolução prequential dos dois modelos;
- histórico de cada predição em CSV.

Na simulação prequential, há inicialmente três exemplos de cada classe. Para
cada evento seguinte, o modelo primeiro faz a previsão sem conhecer sua
resposta; depois recebe a confirmação, incorpora o evento ao histórico e é
retreinado antes do próximo evento. Como a coleta original está agrupada por
roteiro e classe, a ordem simulada intercala as classes de forma determinística.
Ela representa aquisição progressiva controlada, e não a cronologia original.

É possível selecionar manualmente os atributos usados pela regressão:

```bash
# Remover atributos específicos
python -m experiments.personalized_ingestion.visualize \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01 \
  --exclude-features present_G3

# Usar somente uma lista explícita
python -m experiments.personalized_ingestion.visualize \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01 \
  --include-features count_G1 count_G2 count_G4 sequence_length n_changes
```

Os nomes devem corresponder aos registrados em `feature_ranking.csv`. A seleção
afeta somente a regressão logística; o DTW compara diretamente a sequência
Viterbi. Para preservar um experimento, informe um `--output-dir` próprio. O
resumo JSON salva a semente e a lista completa de atributos incluídos/excluídos,
e o histórico CSV preserva a ordem exata dos eventos.

## Negativos sintéticos com G3

```bash
python -m experiments.personalized_ingestion.synthetic_experiment \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01 \
  --synthetic-train-sizes 0 5 10 20 40 80 \
  --hard-fraction 0.25 \
  --repetitions 10 \
  --seed 42
```

O experimento gera negativos contrafactuais contendo G3. A semântica adotada é:
G1 abrir o frasco, G2 pegar o comprimido, G3 levar à boca, G4 tomar água e G5
repouso/transição. Portanto, a alimentação sintética não contém G1/G2: ela usa
G3 repetido, G5 entre ações e G4 opcional. As durações são amostradas das
sequências Viterbi reais. A configuração, o dataset sintético JSONL, todas as
repetições e o resumo são preservados.

O gerador opera no nível dos rótulos Viterbi. Ele é um teste de robustez, não
uma simulação fisiologicamente validada dos sinais inerciais ao comer.

Para comparar visualmente atributos reais e sintéticos:

```bash
python -m experiments.personalized_ingestion.synthetic_heatmap \
  --results-json output/UUID/posproc/results_dict.json \
  --subject subject01 \
  --synthetic-jsonl experiments/personalized_ingestion/synthetic_results/eating_semantic_v2/synthetic_sequences.jsonl \
  --synthetic-count 80
```

São gerados um heatmap por episódio e outro com as médias padronizadas de não
ingestão real, alimentação sintética e ingestão real.

## Limitação experimental

No dataset atual, S01/S02/S05 são positivos e contêm G3, enquanto S03/S04 são
negativos e não contêm G3. Logo, desempenho alto pode representar reconhecimento
do roteiro da coleta, e não generalização para ingestões naturais. É necessário
coletar negativos difíceis contendo G3 e dados em dias/condições diferentes.

## Aprendizado contínuo

A confirmação de um evento deve ser anexada a um histórico imutável contendo
sequência, resposta, horário e versão do modelo. O DTW incorpora a nova
referência diretamente. A regressão deve ser retreinada periodicamente com todo
o histórico confirmado; com esse volume, isso é mais seguro e barato do que
atualizar apenas com a última amostra.
