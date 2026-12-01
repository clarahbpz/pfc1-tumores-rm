# Data card (preliminar)

## Fonte principal: base do Kaggle (Hashemi, 2023)

- **Identificação:** `mohammadhossein77/brain-tumors-dataset`, versão 3, obtida via `kagglehub`.
- **Licença:** CC0 1.0 (domínio público)
- **Conteúdo:** 21.672 arquivos em 4 pastas: glioma (6.307), meningioma (6.391), hipófise (5.908) e normal (3.066). Sem a hipófise, são as 15.764 imagens do artigo de referência.
- **Anotações:** apenas a classe, pela pasta. Não há caixas, máscaras nem identificação do paciente.
- **Resolução:** a descrição da base diz que todas as imagens foram redimensionadas para 224×224. Na versão 3, porém, todas as normais têm 224×224, mas parte das imagens com tumor tem 512×512.
- **Aumento de dados declarado na descrição:** ruído sal e pimenta, equalização de histograma, rotação, ajuste de brilho e espelhamento horizontal e vertical. A descrição não indica quais arquivos são cópias de quais.

### Achados da auditoria (notebook 01)

- **Cópias aumentadas (identificadas e removidas):** 16.159 arquivos são cópias de outras imagens (espelhamento, rotação, recorte, brilho, contraste, ruído impulsivo). Depois de removê-las e de excluir 6 grupos com rótulos conflitantes, restam **5.507 imagens únicas**.
- **Vazamento:** numa divisão aleatória por imagem, 85,8% das imagens de teste teriam uma cópia no treino.
- **Composição:** 2.232 das imagens únicas vêm da base Figshare; 3.275 vêm de outras fontes.

### Partições adotadas (por grupo, 70/15/15, estratificadas)

| Classe | Treino | Validação | Teste |
|---|---|---|---|
| Glioma | 1.343 | 368 | 264 |
| Meningioma | 932 | 183 | 247 |
| Hipófise | 1.146 | 203 | 200 |
| Normal | 420 | 102 | 99 |
| **Total** | **3.841** | **856** | **810** |

O teste está **lacrado** até o PFC2.

## Fonte auxiliar: base Figshare (Cheng et al., 2015)

- **Identificação:** artigo 1512427 no Figshare; cópia pública `chehablab/JCBTD` no Hugging Face.
- **Licença:** CC BY 4.0.
- **Conteúdo:** 3.064 imagens T1 com contraste, de 233 pacientes, com máscara do tumor desenhada por especialistas.
- **Uso:** 2.292 imagens foram localizadas dentro da base do Kaggle e cederam a identificação do paciente e a caixa dos especialistas.

## Anotações produzidas no projeto

| Tipo | Quantidade | Uso |
|---|---|---|
| Caixas de especialistas (transportadas do Figshare) | 1.295 | 800 no treino, 266 na validação, 229 no teste |
| Caixas manuais (não especialistas, `docs/regras_anotacao.md`) | 145 (+20 de concordância) | 50 na validação, 95 no teste |
| Pseudo-rótulos do YOLO11 | 798 | 706 do treino (usados no detector D2), 92 da validação (não usados no treino) |

## Riscos e limitações conhecidos

- **Atalho:** tamanho e brilho predizem a classe acima do acaso, e parte das normais parece ser ponderada em T2.
- **Vazamento residual:** fora do Figshare não há identificação do paciente.
- **Caixas transportadas:** pelos cantos, ficam um pouco maiores quando há rotação.
- **Caixas manuais:** mais justas que as dos especialistas (IoU de cerca de 0,65 com eles).

## Uso pretendido

Exclusivamente educacional e experimental, **sem finalidade diagnóstica**.
