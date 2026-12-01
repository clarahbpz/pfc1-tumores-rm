# Model card (preliminar)

> **Uso pretendido:** exclusivamente educacional e experimental. **Não** é um dispositivo médico e **não** deve ser usado para diagnóstico.

## Detector: Faster R-CNN ResNet-50-FPN, configuração D2

- **Tarefa:** localizar e classificar glioma e meningioma (2 classes mais o fundo). As imagens normais entram no treino como exemplos sem objeto.
- **Pesos iniciais:** COCO (Torchvision).
- **Dados de treino:** 800 imagens com caixas de especialistas, 706 com pseudo-rótulos e 300 normais, todas da partição de treino.
- **Treino:** entrada de 512×512, SGD (taxa 0,005, momento 0,9, weight decay 5e-4, cosseno), espelhamento horizontal, 6 épocas, semente 42, GPU T4 (19,5 min).
- **Arquivo:** `modelos/detector_frcnn.pt` (158 MB, 41,4 M parâmetros).

### Métricas na validação (316 imagens com tumor e 100 normais)

| Medida | Valor |
|---|---|
| mAP@0,5 / mAP@0,5:0,95 | 0,844 / 0,539 |
| AP@0,5:0,95 glioma / meningioma | 0,390 / 0,688 |
| IoU média da detecção principal | 0,717 |
| Sensibilidade por imagem (Figshare / outras fontes) | 84,6% / 70,0% |
| Especificidade em imagens normais | 90% |
| Latência, lote 1 (GPU T4 / CPU) | 67 ms / 2,1 s |

### Limitações

- **Resultado preliminar:** uma única execução curta.
- **Validação pequena fora do Figshare:** só 50 imagens.
- **Mais falsos alarmes que o D1:** a especificidade caiu de 98% para 90%.
- **Ainda sem teste:** não foi avaliado no teste lacrado.

## Anotador: YOLO11n (640 px), uma classe

- **Função:** gerar pseudo-rótulos (caixas) para imagens sem caixa verdadeira. Não é usado como classificador.
- **Treino:** 800 caixas de especialistas e 100 normais do treino, por 60 épocas.
- **Limiar:** confiança 0,25, com precisão de 100% e cobertura de 58% nas outras fontes da validação.
- **Revisão:** 0 erros em 100 caixas aceitas (Wilson, 95%: 0% a 3,7%).
- **Arquivo:** `modelos/yolo_anotador.pt` (5,3 MB). A licença do Ultralytics é AGPL-3.0.

## Classificador: ResNet-18, configuração C4

- **Tarefa:** glioma, meningioma ou normal.
- **Validação (653 imagens):** F1 macro de 0,969 e acurácia de 0,969.
- **Atenção:** a classe normal pode ser afetada pelo atalho de tamanho e sequência.
