# Sistema de Recomendação por Imagem

Este projeto implementa um sistema inteligente de recomendação de produtos baseado em imagens, utilizando técnicas avançadas de deep learning para extração de características visuais e análise de similaridade. O objetivo é sugerir produtos similares a partir de uma imagem de referência, facilitando a navegação e descoberta de itens em lojas virtuais, melhorando a experiência do usuário e potencializando vendas.

## Sumário

- [Visão Geral](#visão-geral)
- [Estrutura do Projeto](#estrutura-do-projeto)
- [Fluxo de Trabalho](#fluxo-de-trabalho)
- [Pré-processamento de Dados](#pré-processamento-de-dados)
- [Extração de Características](#extração-de-características)
- [Sistema de Recomendação](#sistema-de-recomendação)
- [Avaliação dos Resultados](#avaliação-dos-resultados)
- [Visualização das Recomendações](#visualização-das-recomendações)
- [Como Executar](#como-executar)
- [Dependências](#dependências)
- [Implantação Opcional com AWS Elastic Beanstalk](#implantação-opcional-com-aws-elastic-beanstalk)
- [Referências](#referências)

---

## Visão Geral

O sistema utiliza um conjunto de imagens de produtos e seus metadados (categoria, cor, uso, etc.) para construir recomendações baseadas em similaridade visual. A abordagem principal envolve:

- Carregamento e pré-processamento das imagens e metadados.
- Extração de vetores de características usando modelos de deep learning pré-treinados (ex: ResNet, VGG, EfficientNet).
- Cálculo de similaridade entre imagens para sugerir produtos relacionados.
- Avaliação quantitativa e qualitativa das recomendações.
- Visualização dos resultados para análise e validação.

Este sistema pode ser integrado a plataformas de e-commerce, auxiliando usuários a encontrar produtos visualmente semelhantes, mesmo sem informações textuais detalhadas.

---

## Estrutura do Projeto

A estrutura do projeto é organizada da seguinte forma:

```
d:
└── codigos
    └── RecomendacaoPorImagem
        ├── dados
        │   ├── imagens
        │   └── metadados
        ├── modelos
        ├── notebooks
        └── src
            ├── __init__.py
            ├── pre_processamento.py
            ├── extracao_caracteristicas.py
            ├── sistema_recomendacao.py
            └── avaliacao.py
```

- `dados/`: Contém as imagens e metadados dos produtos.
- `modelos/`: Armazena os modelos de deep learning utilizados para extração de características.
- `notebooks/`: Jupyter notebooks para exploração de dados e protótipos.
- `src/`: Código fonte do projeto, dividido em módulos para pré-processamento, extração de características, sistema de recomendação e avaliação.

---

## Fluxo de Trabalho

O fluxo de trabalho para gerar recomendações é o seguinte:

1. **Carregamento dos Dados**: Imagens e metadados são carregados do download de dataset do Kaggle [Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).
2. **Pré-processamento**: As imagens passam por um processo de redimensionamento, normalização e aumento de dados para melhorar a robustez do modelo.
3. **Extração de Características**: Utiliza-se um modelo de deep learning pré-treinado para extrair características relevantes das imagens.
4. **Construção do Modelo de Recomendação**: Um modelo é treinado para aprender a similaridade entre as imagens com base nas características extraídas.
5. **Geração de Recomendações**: Para uma imagem de entrada, o sistema retorna as imagens mais similares do conjunto.
6. **Avaliação**: As recomendações são avaliadas quanto à sua relevância e precisão.
7. **Visualização**: As recomendações são apresentadas de forma visual para facilitar a análise.

---

## Pré-processamento de Dados

O pré-processamento das imagens envolve as seguintes etapas:

- Redimensionamento para um tamanho padrão (ex: 224x224 pixels).
- Normalização dos valores dos pixels para a faixa [0, 1].
- Aumento de dados (data augmentation) como rotação, translação e espelhamento para aumentar a variabilidade do conjunto de treinamento.

Os metadados são limpos e organizados, tratando valores ausentes e convertendo categorias em formatos numéricos quando necessário.

---

## Extração de Características

A extração de características é realizada utilizando modelos de deep learning, como ResNet, VGG ou EfficientNet, que são capazes de capturar informações visuais relevantes das imagens.

As características extraídas são vetores numéricos que representam cada imagem em um espaço de alta dimensão. Esses vetores são utilizados para calcular a similaridade entre as imagens.

---

## Sistema de Recomendação

O sistema de recomendação é baseado na similaridade entre as características das imagens. Para recomendar produtos similares, o sistema:

1. Recebe uma imagem de entrada.
2. Extrai suas características utilizando o modelo de deep learning.
3. Compara as características da imagem de entrada com as características de todas as outras imagens do conjunto, calculando um índice de similaridade.
4. Retorna as imagens com maior índice de similaridade como recomendações.

---

## Avaliação dos Resultados

A avaliação do sistema de recomendação é feita através de:

- **Métricas Quantitativas**: Como precisão, revocação e F1-score, que medem a exatidão das recomendações.
- **Avaliação Qualitativa**: Análise visual das recomendações para verificar sua relevância e utilidade.

---

## Visualização das Recomendações

As recomendações geradas pelo sistema são visualizadas utilizando gráficos e painéis interativos, que permitem explorar as imagens recomendadas e suas similaridades.

---

## Como Executar

Para executar o projeto em sua máquina, siga os seguintes passos:

1. Clone o repositório do projeto.
2. Instale as dependências necessárias (ver seção Dependências).
3. Execute o script principal para iniciar o sistema de recomendação.

---

## Dependências

As dependências necessárias para o projeto incluem:

- Python 3.x
- Bibliotecas de deep learning (TensorFlow, Keras, PyTorch, etc.)
- Bibliotecas para manipulação de dados e imagens (Pandas, NumPy, OpenCV, etc.)
- Bibliotecas para visualização (Matplotlib, Seaborn, etc.)

---

## Implantação Opcional com AWS Elastic Beanstalk

Para usuários interessados em implantar o sistema de recomendação como um serviço web, é possível utilizar o AWS Elastic Beanstalk. Este serviço facilita a implantação e escalabilidade de aplicações web desenvolvidas em diversas linguagens e frameworks.

Os passos básicos para a implantação são:

1. **Preparar a Aplicação**: Estruturar a aplicação conforme as diretrizes do Elastic Beanstalk, incluindo arquivos de configuração necessários.
2. **Criar um Ambiente no Elastic Beanstalk**: Através do console da AWS, criar um novo ambiente para a aplicação, escolhendo a plataforma adequada (ex: Python).
3. **Fazer o Deploy da Aplicação**: Enviar o código da aplicação para o Elastic Beanstalk, que cuidará do provisionamento dos recursos e da configuração do ambiente.
4. **Configurar o Domínio e SSL**: Opcionalmente, configurar um domínio personalizado e um certificado SSL para acesso seguro ao serviço.
5. **Monitorar e Escalar**: Utilizar as ferramentas de monitoramento da AWS para acompanhar o desempenho da aplicação e escalar os recursos conforme a demanda.

---

## Referências
- [Kaggle - Fashion Product Images Small](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)

---