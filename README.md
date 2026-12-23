# ❤️ Monitor de Frequência Cardíaca via Webcam (rPPG) — estimativa de BPM sem contato, do vídeo da webcam à análise espectral

### Python · OpenCV · NumPy · Matplotlib · DSP (filtro FIR, FFT) · Pirâmides Gaussianas · rPPG

![python](https://img.shields.io/badge/python-3-4a5563) ![license](https://img.shields.io/badge/license-MIT-4a5563)-4a5563)

## Status

🟢 **Concluído — Projeto de portfólio / Processamento Digital de Sinais**

Projeto desenvolvido para a disciplina de **Processamento Digital de Sinais em Tempo Discreto**, no Programa de Pós-Graduação em Engenharia Elétrica da **UFSCar**.

O sistema implementa um monitor de frequência cardíaca em tempo real utilizando **Fotopletismografia Remota (rPPG)**, explorando processamento de vídeo, análise de variações cromáticas da pele, filtragem digital e análise espectral para estimar a frequência cardíaca a partir de uma webcam convencional.

---

## Descrição / Contexto

A proposta é extrair sinais relacionados ao pulso cardíaco a partir de pequenas variações na coloração da pele observadas nos frames de vídeo.

O fluxo geral é:

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        n1["Webcam"] --> n2["Captura de Frames"] --> n3["Processamento da Região de Interesse"] --> n4["Extração do Sinal rPPG"]
    end
    subgraph R2[" "]
        direction LR
        n5["Filtragem Digital"] --> n6["FFT"] --> n7["Pico de Frequência"] --> n8["Estimativa de BPM"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

O projeto combina **Visão Computacional, Processamento Digital de Sinais e análise de sinais biomédicos** em uma aplicação de monitoramento sem contato físico.

---

## 🎯 Objetivo

Desenvolver um sistema capaz de estimar a frequência cardíaca utilizando somente uma webcam, aplicando técnicas de:

- Fotopletismografia Remota;
- Visão Computacional;
- Processamento Digital de Sinais;
- Filtragem FIR;
- Transformada de Fourier;
- Análise espectral.

---

## ⚙️ Funcionalidades

- Captura de vídeo em tempo real;
- Processamento de frames com OpenCV;
- Extração de informações relacionadas à variação de coloração da pele;
- Aplicação de processamento espacial;
- Filtragem do sinal;
- Análise espectral por FFT;
- Identificação do pico correspondente à frequência cardíaca;
- Conversão da frequência detectada para BPM;
- Monitoramento em tempo real utilizando webcam.

---

## ⚙️ Funcionamento — Pipeline de Processamento

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        n1["1. Captura do vídeo"] --> n2["2. Processamento dos frames"] --> n3["3. Extração da informação cromática"] --> n4["4. Processamento espacial"] --> n5["5. Extração do sinal temporal"]
    end
    subgraph R2[" "]
        direction LR
        n6["6. Aplicação do filtro FIR"] --> n7["7. Transformada de Fourier"] --> n8["8. Identificação do pico espectral"] --> n9["9. Conversão para BPM"] --> n10["10. Exibição da frequência cardíaca"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

---

## 🛠️ Tecnologias e Conceitos

| Categoria | Tecnologia / Conceito |
|---|---|
| Linguagem | Python |
| Visão Computacional | OpenCV |
| Computação Numérica | NumPy |
| Processamento de Sinais | DSP |
| Sinal Biomédico | rPPG / PPG |
| Filtragem | FIR |
| Análise Espectral | FFT |
| Processamento Espacial | Pirâmides Gaussianas |
| Captura | Webcam |

---

## Fotopletismografia Remota (rPPG)

A **rPPG** permite estimar informações relacionadas ao pulso cardíaco a partir de alterações muito sutis na coloração da pele observadas por uma câmera.

No projeto, o vídeo é processado para extrair um sinal temporal relacionado às variações do fluxo sanguíneo microvascular.

```mermaid
flowchart LR
    n1["Webcam"] --> n2["Variações cromáticas"] --> n3["Sinal temporal"] --> n4["Filtragem"] --> n5["Análise espectral"] --> n6["Frequência cardíaca"]
```

---

## Pirâmides Gaussianas

O processamento utiliza pirâmides Gaussianas para decomposição espacial e redução de ruído.

Foram implementadas funções relacionadas à construção e reconstrução das imagens, incluindo:

```text
buildGauss
reconstructFrame
```

Essa etapa contribui para a decomposição espacial utilizada no processamento do sinal.

---

## Filtro Digital FIR

Para isolar a faixa de frequência correspondente à frequência cardíaca humana, o projeto utiliza um **filtro passa-banda FIR**.

A banda considerada é:

```text
1 Hz — 2 Hz
```

correspondente aproximadamente a:

```text
60 — 120 BPM
```

O projeto também considera uma faixa de operação de frequência cardíaca de aproximadamente:

```text
45 — 180 BPM
```

A implementação utiliza uma janela Gaussiana para o projeto do filtro.

A frequência de corte é definida dinamicamente a partir do FPS da câmera.

---

## Máscara de Frequência

Após a transformação para o domínio da frequência, o sistema aplica uma máscara para preservar somente os componentes dentro da banda de interesse.

```mermaid
flowchart LR
    n1["Sinal original"] --> n2["FFT"] --> n3["Máscara passa-banda"] --> n4["Remoção de componentes fora da banda"] --> n5["Sinal filtrado"] --> n6["Pico espectral"]
```

A abordagem ajuda a reduzir componentes associados a ruídos e variações de iluminação e movimento.

---

## Transformada de Fourier

A **FFT (Fast Fourier Transform)** é utilizada para transformar o sinal temporal em sua representação no domínio da frequência.

O principal objetivo é identificar o pico espectral correspondente ao pulso cardíaco.

```mermaid
flowchart LR
    n1["Sinal temporal"]
    n2["FFT"]
    n3["Espectro de frequência"]
    n4["Maior componente na banda cardíaca"]
    n5["BPM"]
    n1 --> n2 --> n3 --> n4 --> n5
```

---

## 📊 Resultados

O sistema foi validado comparando a frequência obtida pela webcam com uma medição simultânea realizada por smartwatch.

Resultado observado:

```text
Frequência detectada:
79,5 — 83,4 BPM
```

Os resultados obtidos apresentaram consistência com a faixa observada durante a validação experimental descrita no projeto.

> A comparação foi realizada como validação experimental do projeto e não constitui validação clínica do sistema.

---

## 🏗️ Arquitetura Conceitual

```mermaid
flowchart TB
    subgraph R1[" "]
        direction LR
        n1["Webcam"] --> n2["OpenCV / Frames"] --> n3["Gaussian Pyramid Processing"] --> n4["rPPG Signal"]
    end
    subgraph R2[" "]
        direction LR
        n5["FIR Filter"] --> n6["FFT"] --> n7["Frequency Peak"] --> n8["BPM Output"]
    end
    R1 --> R2
    style R1 fill:none,stroke:none
    style R2 fill:none,stroke:none
```

---

## ▶️ Como rodar localmente

### Requisitos

- Python;
- Webcam;
- OpenCV;
- NumPy;
- Matplotlib (importado por `sinais.py`).

### Instalar dependências

```bash
pip install numpy opencv-python matplotlib
```

### Clonar o repositório

```bash
git clone https://github.com/Yuri-Fernando/Monitor-de-frequencia-Cardiaca-por-WEB-CAM..git
cd Monitor-de-frequencia-Cardiaca-por-WEB-CAM.
```

> O nome do repositório termina em ponto; no Windows, clone informando uma pasta de destino sem o ponto final (ex.: `git clone <url> Monitor-WEBCAM`).

### Executar

A implementação principal está em [`sinais.py`](sinais.py) (não há `main.py` versionado). Sem argumento, o script abre a webcam padrão; opcionalmente recebe o caminho de um vídeo como primeiro argumento:

```bash
python sinais.py
# ou, a partir de um arquivo de vídeo
python sinais.py <video.avi>
```

O sistema inicia a captura da webcam e executa o pipeline de processamento em tempo real. Comandos não reexecutados nesta revisão de documentação.

---

## 📁 Estrutura do repositório

```text
Monitor-WEBCAM/
├── sinais.py               # captura, pirâmide, FIR, FFT, BPM
├── image.png               # captura de tela do monitor em execução
├── Projeto Final.iml       # projeto da IDE (PyCharm)
├── aws.xml · misc.xml · modules.xml · profiles_settings.xml · workspace.xml  # configuração da IDE
└── LICENSE · README.md
```

Não há `.gitignore`: os XML da IDE (PyCharm) foram versionados junto com o código; saídas geradas durante a execução não são versionadas.

---

## O que este projeto demonstra

- Processamento Digital de Sinais;
- Processamento de sinais biomédicos;
- Fotopletismografia Remota;
- Visão Computacional;
- OpenCV;
- Processamento de vídeo;
- Pirâmides Gaussianas;
- Filtros digitais FIR;
- Transformada de Fourier;
- Análise espectral;
- Extração de sinais a partir de vídeo;
- Processamento em tempo real;
- Integração entre Python e processamento de sinais.

---

## 🚀 Aplicações — Casos de Uso Experimentais

A abordagem pode servir como base para pesquisa e prototipagem em:

- Monitoramento remoto;
- Biofeedback;
- Telemedicina;
- Análise não invasiva de sinais fisiológicos;
- Human-computer interaction;
- Estudos de processamento de sinais biomédicos.

Esses casos representam possibilidades de aplicação da técnica e não validações clínicas do sistema.

---

## ⚠️ Limitações

- O sistema depende da qualidade da webcam;
- Iluminação pode afetar o sinal extraído;
- Movimento do usuário pode introduzir artefatos;
- O resultado depende do FPS e das características da câmera;
- O projeto foi validado em um cenário experimental específico;
- Não substitui equipamentos médicos ou dispositivos clínicos;
- A validação com smartwatch não equivale a validação clínica.

---

## 🗺️ Roadmap

**F0 — Pipeline rPPG em tempo real** ✅ Concluída — captura, pirâmides Gaussianas, filtro FIR, FFT e estimativa de BPM em `sinais.py`.

**F1 — Validação experimental comparativa** ✅ Concluída — comparação com smartwatch (79,5 — 83,4 BPM), sem valor clínico.

**F2 — Melhorias futuras** ⏳ Planejada — itens abaixo, nenhum implementado nesta versão.

### 🔮 Melhorias Futuras

- Detecção automática da região de interesse;
- Métodos rPPG mais robustos;
- Implementação de POS, CHROM ou ICA;
- Compensação de movimento;
- Redução adaptativa de ruído;
- Suporte a diferentes condições de iluminação;
- Validação com maior número de participantes;
- Comparação com diferentes dispositivos de referência;
- Processamento em tempo real mais robusto;
- Estimativa de outras métricas fisiológicas;
- Interface gráfica dedicada.

---

## 🖼️ Evidências

<p align="center">
<a href="image.png"><img src="image.png" width="100%"></a>
<br><sub>Captura de tela versionada no repositório.</sub>
</p>

---

## 📚 Referências

- McDuff, J. D. et al. (2017). *Fusing Partial Camera Signal for Non-Contact Pulse Rate Variability Measurement.*
- Proakis, J. G. (2007). *Digital Signal Processing.*

---

## Status

🟢 **Concluído**

O projeto possui sua implementação principal concluída, incluindo:

- ✅ Captura de vídeo por webcam;
- ✅ Processamento com OpenCV;
- ✅ Extração de sinal rPPG;
- ✅ Pirâmides Gaussianas;
- ✅ Filtragem FIR;
- ✅ Máscara de frequência;
- ✅ Transformada de Fourier;
- ✅ Estimativa de BPM;
- ✅ Processamento em tempo real;
- ✅ Validação experimental comparativa;
- ✅ Documentação técnica.

O projeto permanece como uma aplicação prática de **Processamento Digital de Sinais, Visão Computacional e Engenharia Biomédica**, desenvolvida no contexto acadêmico de pós-graduação em Engenharia Elétrica.

---

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

### Coautores do projeto

**André L. C. S. Santos**  
**Thales M. Marques**  
**Yuri F. Dubbern**

---

## Licença

MIT — ver [LICENSE](LICENSE).
