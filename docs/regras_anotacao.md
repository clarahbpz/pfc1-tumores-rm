# Regras de anotação manual (PFC1)

Ferramenta: [makesense.ai](https://www.makesense.ai), exportação em formato YOLO.

1. **Rótulo único:** `tumor`. A classe já vem da pasta; aqui só importa **onde** está o tumor.
2. **Uma caixa por tumor**, justa em volta da lesão visível (borda do realce), sem margem extra.
3. **Não incluir o edema** em volta, só a lesão. Supôs-se que esse era o critério das máscaras do Figshare.
4. **Em caso de dúvida**, ou se não achar o tumor, não desenhar e anotar o nome da imagem numa lista de dúvidas.
5. **Exportar** em formato YOLO (zip com um `.txt` por imagem) e salvar como `anotacao/rotulos_A.zip` ou `rotulos_B.zip` no Drive.

## Divisão do trabalho

| Conjunto | Fonte | Pessoa A | Pessoa B | As duas |
|---|---|---|---|---|
| Validação | outras fontes | 26 | 24 | — |
| Validação | Figshare (concordância) | — | — | 20 |
| Teste | outras fontes | 50 | 50 | — |

## Resultado da concordância (20 imagens do Figshare)

- **A × B:** IoU média de 0,78.
- **A × especialistas:** 0,65.
- **B × especialistas:** 0,64.

As caixas manuais ficaram mais justas que as dos especialistas, ou seja, a regra 3 não coincide com o critério deles. No PFC2, a regra será ajustada nessas 20 imagens antes de novas anotações.
