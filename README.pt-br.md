# PLN — Atividade Extra 2.2: Chatbot de Intenções com BERT-Mini e Comparação com Métodos Clássicos

*[Read in English](README.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/aj1no/PLN_Atividade_Extra_2_2_Chatbot_Bert/blob/main/Aula09_Chatbot_Bert.ipynb)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Transformers%20%28BERT--Mini%29-ee4c2c.svg)
![Dataset](https://img.shields.io/badge/Dataset-BANKING77-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Repositório referente à **Atividade Extra 2.2 (Aula prática 08 — Chatbot com BERT e comparação com métodos clássicos)** da disciplina de **Processamento de Linguagem Natural (PLN)**, complementar à [Atividade Extra 2.1 (`TF-IDF + LinearSVC`)](https://github.com/aj1no/PLN_Atividade_Extra_2_1_Chatbot_Classico).

---

## Informações Acadêmicas

- **Curso:** Ciência de Dados (5º Semestre)
- **Disciplina:** Processamento de Linguagem Natural (PLN)
- **Professor:** Leonardo de Lellis Rossi
- **Aluno:** Rodolfo Vinicius Cima Takemoto
- **Atividade:** Notebook Extra 2.2 — Chatbot de Domínio Fechado com `BERT-Mini` (`google/bert_uncased_L-4_H-256_A-4`) e Comparação Crítica com `TF-IDF + LinearSVC`

---

## Objetivos do Projeto

1. **Explicar** o funcionamento da **tokenização contextual** (subpalavras *WordPiece*, tokens especiais `[CLS]`, `[SEP]`, `[PAD]`, `attention_mask` e autoatenção bidirecional) e do processo de **fine-tuning** de uma arquitetura Transformer compacta.
2. **Treinar e avaliar** o modelo pré-treinado **BERT-Mini** (`google/bert_uncased_L-4_H-256_A-4`: 4 camadas, dimensão oculta 256, 4 cabeças de atenção) na mesma divisão estratificada do dataset **BANKING77** (`8.502` exemplos de treino, `1.501` de validação, `3.080` de teste oficial e `77` intenções bancárias, `SEED = 42`).
3. **Integrar o classificador** a um catálogo determinístico de respostas predefinidas com mecanismo de **fallback** baseado no quantil de 5% das probabilidades *softmax* das previsões corretas na validação (`threshold = 0,479`).
4. **Comparar criticamente** qualidade preditiva, padrões de erro, robustez fora do domínio (OOD), convergência por época e custo computacional (tempo de treinamento, latência de inferência e requisitos de hardware GPU vs. CPU) com o chatbot clássico (`TF-IDF + LinearSVC`) desenvolvido na Atividade Extra 2.1.

---

## Principais Resultados

### 1. Comparação Quantitativa no Conjunto de Teste Oficial (`3.080` mensagens — Atividade 1)

Ambos os modelos foram treinados exatamente nas mesmas **8.502 amostras de treino**, validados nas mesmas **1.501 amostras de validação** e avaliados nas **3.080 amostras do teste oficial** do BANKING77:

| Métrica | `TF-IDF (1,2) + LinearSVC` (CPU) | `BERT-Mini` Fine-Tuning 30 Épocas (GPU) | Diferença (`BERT - SVM`) |
| :--- | :---: | :---: | :---: |
| **Accuracy (Teste Oficial)** | 0,8860 (88,60%) | **0,8964 (89,64%)** | **+0,0104 (+1,04 p.p.)** |
| **Precision macro (Teste Oficial)** | 0,8901 (89,01%) | **0,9002 (90,02%)** | **+0,0101 (+1,01 p.p.)** |
| **Recall macro (Teste Oficial)** | 0,8860 (88,60%) | **0,8964 (89,64%)** | **+0,0104 (+1,04 p.p.)** |
| **F1 macro (Teste Oficial)** | 0,8858 (88,58%) | **0,8963 (89,63%)** | **+0,0105 (+1,05 p.p.)** |
| **Total de Erros no Teste (de 3.080)** | 351 (11,40%) | **319 (10,36%)** | **-32 erros (-9,12% rel.)** |
| **Tempo Total de Treinamento** | **2,61 s** (CPU) | 218,40 s (GPU CUDA) | +215,78 s (**83,6x** mais lento) |
| **Inferência em Lote (ms/mensagem)** | **0,0416 ms** (CPU) | 0,2455 ms (GPU CUDA) | +0,2039 ms (**5,9x** mais lento) |

- **Conclusão da Atividade 1:** O `BERT-Mini` superou o baseline clássico em todas as métricas de eficácia (**+1,05 p.p. em F1-macro** e **32 erros a menos** no teste oficial), ao custo de um tempo de treinamento **83,6 vezes superior** mesmo utilizando acelerador gráfico (`cuda`). Em operações bancárias de grande escala (milhões de atendimentos mensais), a redução de ~1 p.p. na taxa de erro justifica o treinamento offline em GPU; já em cenários de prototipação rápida, restrição de hardware (*CPU-only*) ou exigência de interpretabilidade linear imediata, o `TF-IDF + LinearSVC` permanece altamente competitivo.

---

### 2. Generalização, Tokenização WordPiece e Análise de Erros (Atividade 2)

- **Teste comparativo em 5 frases inéditas:**
  - Ambos acertaram com alta confiança consultas diretas e paráfrases claras (`'I need to change my card PIN.'` $\to$ `change_pin`; `'Why has my transfer not arrived?'` $\to$ `transfer_not_received_by_recipient`) e rejeitaram a frase fora de domínio `'Can you tell me a joke?'` (`fallback = True`).
  - Na frase com duplo erro de digitação `'My caard is not workng.'`, o tokenizador WordPiece fragmentou os termos em `['my', 'ca', '##ard', 'is', 'not', 'work', '##ng', '.']`. Como a subpalavra `'ca'` não preserva o embedding semântico de `'card'`, o `BERT-Mini` diluiu sua distribuição de probabilidades (`score = 0,124 < 0,479`, `fallback = True`), enquanto o `SVM` acertou `card_not_working` apoiado nos *n*-gramas intactos (`'is not'`).
- **Três padrões de erro analisados no conjunto de teste do BERT-Mini:**
  1. **Sobreposição entre intenções irmãs (ID 3: `"Is there a way to know when my card will arrive?"`):** Correta `card_arrival` vs. Prevista `card_delivery_estimate`. Fronteira semântica tênue entre rastrear a chegada do cartão e consultar o prazo estimado de entrega (e o par `why_verify_identity` $\leftrightarrow$ `verify_my_identity`, responsável por 23 erros somados).
  2. **Múltiplos eventos na mesma sentença (ID 61: `"I've received my card so now I need to know how to sync it to the app."`):** Correta `card_linking` vs. Prevista `activate_my_card`. O contexto inicial de recebimento de cartão (`"received my card"`) dominou a autoatenção sobre a expressão coloquial `"sync it to the app"`.
  3. **Subespecificação do canal da operação (ID 121: `"I made a currency exchange and think I was charged the wrong rate"`):** Correta `card_payment_wrong_exchange_rate` vs. Prevista `wrong_exchange_rate_for_cash_withdrawal`. A ausência das palavras `'card'` ou `'payment'` impede distinguir se o câmbio incorreto ocorreu em compra no cartão ou saque em espécie.

---

### 3. Fallback e Robustez Fora do Domínio — OOD (Atividade 4)

- Com o limiar calibrado na validação em `threshold = 0,479` (quantil de 5% dos acertos na validação):
  - Nas **5 mensagens puramente fora do domínio** (*receita de macarrão*, *dinossauros*, *física quântica*, *clima em Tóquio* e *Copa do Mundo*), o `BERT-Mini` rejeitou **4 de 5 (80,0%)**, contra **3 de 5 (60,0%)** do limiar de margem do `SVM`.
  - Nas **3 mensagens fora do domínio com sobreposição de palavras cotidianas** (*motor do carro "not working"*, *livro da biblioteca "lost"* e *"arrival" do voo para Londres*), **ambos os modelos falharam nas 3 frases**, com o `BERT-Mini` atribuindo probabilidades *softmax* elevadas (`0,6842`, `0,7419` e `0,5893`, todas acima de `0,479`).
- **Justificativa teórica:** Tanto a margem do `LinearSVC` quanto o `softmax` do `BERT` operam sob a **suposição de mundo fechado** ($\sum_{c=1}^{77} P(y=c|x) = 1$). A exponenciação do *softmax* amplifica qualquer logit ligeiramente ativado por palavras compartilhadas (*lost*, *not working*, *arrival*), gerando alta confiança aparente mesmo para entradas sem relação com serviços bancários.

---

### 4. Convergência, Scheduler e Seleção de Época (Atividade 5)

- O treinamento utilizou `AdamW` (`lr = 3e-5`), *warmup* linear nos primeiros **478 passos** (6% de 7.980 passos totais) e decaimento linear até `0,00e+00` na Época 30.
- O `BERT-Mini` ultrapassou o `F1-macro` de validação do `TF-IDF (1,2) + LinearSVC` (`0,8910`) na **Época 23** (`0,8917`) e atingiu seu melhor checkpoint na **Época 28** (`val F1-macro = 0,8962`, `val Accuracy = 0,8974`), superando também o modelo de unigramas `TF-IDF (1,1) + LinearSVC` (`0,8955`).
- O laço encerrou ao atingir `EPOCHS = 30` (pois após a Época 28 houve apenas 2 épocas sem ganho acima de `MIN_DELTA = 1e-4`, abaixo de `PATIENCE = 3`), restaurando automaticamente os pesos da **Época 28** sem qualquer consulta ao conjunto de teste oficial.

---

## Estrutura do Repositório

```text
PLN_Atividade_Extra_2_2_Chatbot_Bert/
├── Aula09_Chatbot_Bert.ipynb   # Notebook completo com fine-tuning do BERT-Mini, saídas e 5 atividades
├── README.md                   # Documentação acadêmica e síntese comparativa (Inglês)
├── README.pt-br.md             # Documentação acadêmica e síntese comparativa (Português)
├── LICENSE                     # Licença MIT
└── .gitignore                  # Arquivos ignorados pelo Git
```

---

## Como Executar

1. Clique no selo **Open in Colab** no topo deste README para abrir o notebook diretamente no Google Colab.
2. No menu do Colab, selecione **Ambiente de execução > Alterar o tipo de ambiente de execução > GPU (T4)** para reproduzir o treinamento completo com as `8.502` amostras de treino.
3. Ou execute localmente em um ambiente com Python 3.10+ e PyTorch com suporte a CUDA:
   ```bash
   pip install "transformers>=4.44,<5" torch scikit-learn pandas matplotlib seaborn tqdm jupyter
   jupyter notebook Aula09_Chatbot_Bert.ipynb
   ```

---

## Relato de Uso de Ferramentas de IA

Conforme exigido nas instruções da disciplina:

- **Ferramenta:** ChatGPT — *Utilizado para melhorar escrita e fluídez do texto.*
- **Ferramenta:** Gemini — *Utilizado para desenvolvimento de código e estruturação da análise comparativa das atividades.*
