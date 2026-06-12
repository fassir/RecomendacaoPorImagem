<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1F9BD4,50:2E75B6,100:16265F&height=200&section=header&text=RecomendacaoPorImagem&fontSize=44&fontColor=FFFFFF&fontAlignY=38&desc=Sistema%20de%20Recomendação%20Visual%20com%20Deep%20Learning&descAlignY=58&descSize=18&animation=fadeIn" width="100%"/>

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://tensorflow.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![AWS](https://img.shields.io/badge/AWS-232F3E?style=for-the-badge&logo=amazonaws&logoColor=white)](https://aws.amazon.com)

[![Deep Learning](https://img.shields.io/badge/deep%20learning-CNN-FF6F00?style=flat-square)]()
[![Similaridade](https://img.shields.io/badge/similaridade-cosine%20%7C%20euclidean-2E75B6?style=flat-square)]()
[![Deploy](https://img.shields.io/badge/deploy-AWS%20Elastic%20Beanstalk-232F3E?style=flat-square)]()
[![Licença](https://img.shields.io/badge/licença-MIT-blue?style=flat-square)]()

</div>

---

## 📖 Sobre o Projeto

**RecomendacaoPorImagem** é um sistema avançado de recomendação de produtos baseado em **similaridade visual**. Utilizando modelos de **deep learning pré-treinados** (ResNet, VGG16, EfficientNet), o sistema extrai vetores de características de alta dimensionalidade de imagens de produtos e identifica os mais visualmente semelhantes, oferecendo recomendações precisas e relevantes.

> 🧠 **Diferencial:** Enquanto sistemas tradicionais recomendam por histórico de compras ou metadados textuais, este sistema **"vê" os produtos** da mesma forma que um humano, identificando cores, formas, texturas e padrões visuais.

---

## 🗂️ Estrutura do Projeto

```
RecomendacaoPorImagem/
├── 📓 recomendações_de_similaridade_de_imagens.ipynb   # Notebook principal
├── 📁 data/
│   ├── images/           # Base de imagens de produtos
│   └── metadata.csv      # Metadados (categoria, cor, uso)
├── 📁 models/
│   └── feature_vectors/  # Vetores extraídos (cacheados)
└── 📄 README.md
```

---

## 🧠 Arquitetura do Sistema

```
┌─────────────────────────────────────────────────────────────────┐
│                    PIPELINE DE RECOMENDAÇÃO                     │
│                                                                 │
│  ┌──────────────┐    ┌─────────────────┐    ┌───────────────┐  │
│  │  Imagem de   │───▶│  Pré-           │───▶│  Modelo CNN   │  │
│  │  Entrada     │    │  Processamento  │    │  Pré-Treinado │  │
│  │  (JPEG/PNG)  │    │  (resize/norm)  │    │  (ResNet50)   │  │
│  └──────────────┘    └─────────────────┘    └───────┬───────┘  │
│                                                      │          │
│                                            Vetor de  │          │
│                                         Características         │
│                                         (2048 dims)  │          │
│                                                      ▼          │
│  ┌──────────────┐    ┌─────────────────┐    ┌───────────────┐  │
│  │  Top-N       │◀───│  Ranking por    │◀───│  Cálculo de   │  │
│  │  Produtos    │    │  Similaridade   │    │  Similaridade │  │
│  │  Similares   │    │                 │    │  (Cosine/L2)  │  │
│  └──────────────┘    └─────────────────┘    └───────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 🔬 Modelos Pré-Treinados

<div align="center">

| Modelo | Parâmetros | Top-1 Accuracy | Dimensão do Vetor | Uso Ideal |
|--------|-----------|----------------|-------------------|-----------|
| **ResNet50** | 25M | 76.1% | 2048 | Geral — boa relação custo/benefício |
| **VGG16** | 138M | 71.3% | 4096 | Texturas finas e padrões visuais |
| **EfficientNet-B4** | 19M | 82.9% | 1792 | Alta accuracy com menos parâmetros |

</div>

> 💡 Todos os modelos são carregados com pesos **ImageNet** e têm a camada final (classificação) removida para extrair apenas os vetores de características (**feature vectors**).

---

## 🖼️ Pré-Processamento de Imagens

<details>
<summary>🔧 Pipeline de Pré-Processamento</summary>

```python
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.resnet50 import preprocess_input

def preprocess_image(img_path: str, target_size=(224, 224)) -> np.ndarray:
    """
    Carrega e pré-processa uma imagem para extração de features.
    
    Args:
        img_path: Caminho para a imagem
        target_size: Dimensão esperada pelo modelo
    
    Returns:
        Array numpy pré-processado
    """
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array

def extract_features(model, img_path: str) -> np.ndarray:
    """Extrai o vetor de características de uma imagem."""
    img_array = preprocess_image(img_path)
    features = model.predict(img_array, verbose=0)
    return features.flatten()
```

</details>

---

## 📏 Cálculo de Similaridade

<details>
<summary>🧮 Métricas de Distância Implementadas</summary>

```python
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

def cosine_similarity_score(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Similaridade Cosseno — insensível à magnitude do vetor.
    Valor entre -1 (opostos) e 1 (idênticos).
    Ideal para comparar embeddings de alta dimensionalidade.
    """
    return cosine_similarity([vec_a], [vec_b])[0][0]

def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Distância Euclidiana — distância geométrica no espaço de features.
    Quanto menor, mais similar.
    """
    return np.linalg.norm(vec_a - vec_b)

def get_top_n_similar(query_vec, database_vecs, product_ids, n=5):
    """Retorna os N produtos mais similares à imagem de consulta."""
    similarities = [
        (pid, cosine_similarity_score(query_vec, db_vec))
        for pid, db_vec in zip(product_ids, database_vecs)
    ]
    return sorted(similarities, key=lambda x: x[1], reverse=True)[:n]
```

</details>

---

## 🏷️ Metadados de Produtos

<div align="center">

| Campo | Tipo | Descrição | Exemplo |
|-------|------|-----------|---------|
| `product_id` | string | Identificador único | `"SKU-001"` |
| `categoria` | string | Categoria do produto | `"calçados"`, `"roupas"` |
| `cor_principal` | string | Cor dominante | `"azul"`, `"preto"` |
| `uso` | string | Contexto de uso | `"esportivo"`, `"casual"` |
| `feature_vector` | array | Vetor de características | `[0.12, 0.87, ...]` |

</div>

---

## 📊 Avaliação do Sistema

<details>
<summary>📈 Métricas de Avaliação</summary>

**Avaliação Quantitativa:**

| Métrica | Descrição | Fórmula |
|---------|-----------|---------|
| **Precision@K** | Fração de itens relevantes nos K recomendados | P@K = \|Relevantes ∩ Recomendados\| / K |
| **Recall@K** | Fração dos relevantes recuperados até K | R@K = \|Relevantes ∩ Recomendados\| / \|Relevantes\| |
| **MAP** | Média da precisão média por consulta | Mean Average Precision |
| **NDCG** | Ganho cumulativo com desconto normalizado | Penaliza posições mais baixas |

**Avaliação Qualitativa:**
- Inspeção visual das recomendações geradas
- Comparação visual de imagem de consulta vs. recomendadas
- Análise de coerência por categoria e cor

</details>

---

## ☁️ Deploy — AWS Elastic Beanstalk

<details>
<summary>🚀 Guia de Deploy na AWS</summary>

```bash
# 1. Instalar AWS CLI e EB CLI
pip install awscli awsebcli

# 2. Configurar credenciais AWS
aws configure

# 3. Inicializar aplicação Elastic Beanstalk
eb init -p python-3.10 recomendacao-visual --region us-east-1

# 4. Criar ambiente e fazer deploy
eb create production-env
eb deploy

# 5. Abrir aplicação no navegador
eb open
```

**Arquitetura AWS:**
```
Internet → Application Load Balancer
               ↓
         Auto Scaling Group
         ┌──────────────────┐
         │  EC2 Instances   │
         │  (Flask/FastAPI) │
         └──────────────────┘
               ↓
         S3 Bucket (imagens)
         + ElastiCache (vetores)
```

</details>

---

## 🧰 Stack Tecnológico

<div align="center">

[![My Skills](https://skillicons.dev/icons?i=python,tensorflow,aws,git&theme=dark)](https://skillicons.dev)

</div>

<div align="center">

[![Jupyter](https://img.shields.io/badge/Jupyter%20Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)]()
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)]()
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)]()
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=flat-square)]()

</div>

---

## 🚀 Como Executar

```bash
# 1. Clone o repositório
git clone https://github.com/fassir/RecomendacaoPorImagem.git
cd RecomendacaoPorImagem

# 2. Crie ambiente virtual
python -m venv venv
source venv/bin/activate

# 3. Instale dependências
pip install tensorflow scikit-learn numpy matplotlib pillow jupyter

# 4. Abra o notebook
jupyter notebook recomendações_de_similaridade_de_imagens.ipynb
```

---

## 📚 Referências

- [TensorFlow — Transfer Learning](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [ResNet Paper — Deep Residual Learning](https://arxiv.org/abs/1512.03385)
- [EfficientNet Paper](https://arxiv.org/abs/1905.11946)
- [AWS Elastic Beanstalk — Python](https://docs.aws.amazon.com/elasticbeanstalk/latest/dg/create-deploy-python-flask.html)

---

## 👤 Autor

<div align="center">

**Fabio Piassi**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/fabio-piassi)
[![GitHub](https://img.shields.io/badge/GitHub-171515?style=for-the-badge&logo=github&logoColor=white)](https://github.com/fassir)

</div>

---

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:16265F,50:2E75B6,100:1F9BD4&height=120&section=footer" width="100%"/>
