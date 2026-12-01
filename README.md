# Plataforma reprodutível para detecção e classificação de tumores cerebrais em RM — PFC1

Projeto Final de Curso 1 (qualificação), Engenharia de Computação, Universidade Federal de Goiás (UFG).

- **Autores:** Clara Hilbert Polizel e William Iabagata de Afini
- **Orientador:** Prof. Dr. Cássio Dener Noronha Vinhal
- **Artigo de referência:** Santos Júnior et al., "Aplicação do modelo Faster R-CNN para detecção e classificação de tumores cerebrais primários em imagens de ressonância magnética", *RECIIS*, v. 20, e4832, 2026. DOI: [10.29397/reciis.v20.4832](https://doi.org/10.29397/reciis.v20.4832)

> **Aviso:** projeto exclusivamente educacional e experimental, **sem finalidade diagnóstica**. Qualquer uso clínico exigiria dados representativos, validação externa, especialistas, aprovação ética e atendimento à regulação.

## Estrutura

```
notebooks/
  trilha/     M0–M3: trilha de estudo, em CPU, com a base Figshare
  pipeline/   00–06: pipeline final, no Google Colab (GPU T4), com a base do artigo
pfc_utils.py  biblioteca comum dos notebooks 01–06
docs/         data card, model card e regras de anotação
texto/        texto de qualificação (PDF, modelo IEEE)
```

| Notebook | O que faz |
|---|---|
| `trilha/M0_convolucao_numpy` | Convolução 2D implementada em NumPy, filtros de PDI, convolução como transformação linear, limitações do MLP |
| `trilha/M1_primeira_CNN_pytorch` | Autograd, convolução aprendendo o Sobel, LeNet × MLP no MNIST |
| `trilha/M2_dados_e_prototipo1` | Data card da base Figshare, divisão por paciente, ResNet-18 (protótipo 1) |
| `trilha/M3_faster_rcnn_prototipo2` | IoU e âncoras à mão, inferência com Faster R-CNN pré-treinado, ajuste fino curto (protótipo 2) |
| `pipeline/01_dados` | Base do Kaggle, detecção de cópias (aHash → SSCD → SSCD + ORB + RANSAC), divisão sem vazamento, caixas do Figshare |
| `pipeline/02_classificacao` | Classificador em glioma, meningioma e normal (C1–C5) |
| `pipeline/03_anotacao` | Leitura e conferência da anotação manual; concordância |
| `pipeline/04_yolo_anotador` | YOLO11 como anotador; limiar; pseudo-rótulos; revisão |
| `pipeline/05_detector_final` | Faster R-CNN D1 × D2 (com pseudo-rótulos), por fonte |
| `pipeline/06_custo_e_conclusoes` | Microbenchmark e estimativa de recursos do PFC2 |

Os notebooks estão salvos **com as saídas da execução**, como evidência dos resultados do texto.

## Como reproduzir o pipeline (Colab)

1. Crie a pasta `MyDrive/PFC1` no Google Drive e copie para ela o `pfc_utils.py` e os notebooks de `notebooks/pipeline/`.
2. Abra cada notebook no Colab com GPU (Ambiente de execução → Alterar o tipo de ambiente → T4).
3. Rode na ordem: 01 → 02 → 03 → 04 → 05 → 06, sempre com "Executar tudo".
   - O 01 baixa a base do Kaggle (versão 3, via `kagglehub`) e a cópia pública do Figshare (`chehablab/JCBTD`, Hugging Face). A verificação de cópias leva cerca de 40 minutos.
   - O 03 precisa dos arquivos de anotação manual (`anotacao/rotulos_A.zip` e `rotulos_B.zip`), gerados com as regras de `docs/regras_anotacao.md`.
4. Os artefatos (manifesto, registros JSON, figuras e modelos) ficam em `MyDrive/PFC1/artefatos`, `figuras`, `anotacao` e `modelos`.

Os notebooks da trilha (M0–M3) foram rodados localmente no VS Code, em CPU, com a base Figshare (artigo 1512427) colocada em `dados/bruto/`. As dependências deles estão em `notebooks/trilha/requirements.txt`.

## Reprodutibilidade

- **Semente:** 42 em todos os notebooks.
- **Ambiente do pipeline:** Python 3.13.16, PyTorch 2.14.1 (CUDA 13.0), Torchvision 0.29.1, Ultralytics 8.4.218, NumPy 2.4.6, pandas 2.2.3, GPU Tesla T4.
- **Rastreabilidade:** o manifesto (`artefatos/manifesto.csv`, gerado no notebook 01) registra o SHA-256, a classe, o grupo e a partição de cada imagem. Cada notebook grava um registro JSON com versões e resultados.

## Licenças

- **Base do Kaggle** (Hashemi, 2023): CC0 1.0 (domínio público)
- **Base Figshare** (Cheng et al., 2015): CC BY 4.0
- **Ultralytics:** AGPL-3.0
- **Torchvision:** BSD-3-Clause

As imagens **não** estão neste repositório: elas são baixadas das fontes originais.

## Declaração de uso de IA

Este trabalho contou com o auxílio do assistente Claude (Anthropic), como ferramenta de apoio na elaboração e no aprimoramento do código dos notebooks e da `pfc_utils.py`, em explicações de estudo e na redação e revisão do texto. Os autores executaram todos os notebooks, fizeram a anotação manual e a revisão dos pseudo-rótulos, tomaram as decisões metodológicas com o orientador e conferiram os resultados.
