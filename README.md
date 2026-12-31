# AI-Powered Virtual Receptionist for Customer Service

**A Comparative Evaluation of Sparse Statistical, Dense Semantic, and Generative Models for Intent Classification**

Master in Collective Intelligence · School of Collective Intelligence · Université Mohammed VI Polytechnique (UM6P)

## Project overview

This academic group project investigates which natural language processing (NLP) approach is suitable for first-line e-commerce customer support. We compare four configurations across 27 predefined customer-service intents and integrate the selected classifier into a functional Streamlit prototype.

The application identifies the purpose of customer messages, retrieves predefined responses, requests clarification when predictions are uncertain and provides human-support referral instructions. It does not access customer accounts or execute transactions.

## Repository contents

The notebooks retain the experimental outputs and should be reviewed in the following order:

| Notebook | Purpose |
| --- | --- |
| [01 — Exploratory Data Analysis](01_Exploratory_Data_Analysis.ipynb) | Dataset structure, missing values, repeated instructions, label consistency, class distributions and placeholders. |
| [02 — Data Preprocessing](02_Data_Preprocessing.ipynb) | Deduplication, text normalisation, placeholder standardisation and stratified data splitting. |
| [03 — Model Development and Evaluation](03_Model_Development_and_Evaluation.ipynb) | Supervised baselines, hyperparameter tuning, zero-shot strategies, comparative evaluation, error analysis and classifier selection. |
| [04 — Virtual Receptionist](04_Virtual_Receptionist.ipynb) | Confidence threshold evaluation, response knowledge base, Streamlit application and functional testing. |

## Dataset and experimental design

We use the publicly available [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), containing 26,872 original records, 11 broader categories and 27 intent classes.

After removing repeated instructions and duplicates introduced by normalisation, 24,274 unique processed messages remained. The data were split using stratification and random seed 42.

| Subset | Records | Purpose |
| --- | ---: | --- |
| Training (70%) | 16,991 | Supervised classifier training |
| Validation (15%) | 3,641 | Configuration and confidence threshold selection |
| Test (15%) | 3,642 | Final classification evaluation |

The task is single-label, multiclass intent classification. The two supervised approaches use labelled training data; the two generative approaches are evaluated without task-specific training.

## Model configurations

| Approach | Configuration | Method |
| --- | --- | --- |
| Sparse statistical | TF-IDF + Logistic Regression | Statistical text features; 72 hyperparameter combinations |
| Dense semantic | all-MiniLM-L6-v2 + Logistic Regression | Fixed pretrained 384-dimensional embeddings; 12 classifier hyperparameter combinations |
| Generative | Qwen2.5-1.5B-Instruct | Zero-shot classification; three strategies evaluated on a 54-message validation pilot |
| Generative | Gemini 3.5 Flash Lite | Zero-shot classification through Google's API, using intent definitions |

Supervised configurations were selected by validation macro-F1, with accuracy used to resolve ties. Qwen's strategy was selected by pilot macro-F1. The MiniLM encoder was not fine-tuned.

## Key experimental results

### Common balanced test sample (270 messages)

All four final configurations were evaluated on the same ten messages per intent.

| Configuration | Accuracy | Macro-F1 | Valid intent rate | Mean inference latency |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + LR (tuned) | 98.89% | 0.9888 | 100% | 1.7 ms |
| **MiniLM + LR (tuned)** | **99.63%** | **0.9963** | 100% | 19.2 ms |
| Qwen (zero-shot, V2) | 62.96% | 0.6333 | 87.04% | 186.6 ms |
| Gemini (zero-shot) | 95.19% | 0.9513 | 100% | 1,884.3 ms |

### Full supervised test set (3,642 messages)

| Configuration | Accuracy | Macro-F1 | Errors |
| --- | ---: | ---: | ---: |
| TF-IDF baseline | 98.93% | 0.9882 | 39 |
| TF-IDF tuned | 99.31% | 0.9922 | 25 |
| MiniLM baseline | 99.34% | 0.9931 | 24 |
| MiniLM tuned | 99.56% | 0.9954 | 16 |

Hyperparameter tuning improved both supervised classifiers. MiniLM achieved the highest observed classification performance, while TF-IDF recorded the lowest inference latency. MiniLM was selected for the prototype using validation macro-F1 among the tuned supervised classifiers; its semantic representation, low observed latency and potential for organisation-controlled inference further support its suitability for the intended use case.

Latency was measured under different execution conditions (CPU, GPU and external API); these figures are not a controlled hardware benchmark. Gemini's artificial five-second request delay was excluded. The accuracy differences do not establish statistical significance or production-scale superiority.

## Strategic foresight and application design

A scenario-planning exercise explored customer-service futures between 2027 and 2032 using two uncertainties: the complexity of customer messages and demand for automated support.

The group selected **Automation Under Pressure**, a scenario combining complex customer messages with high demand for automation. This informed two implemented features: confidence-based clarification and human-support referral.

### System workflow

```mermaid
flowchart TD
    A[Customer message] --> B[Text preprocessing]
    B --> C[MiniLM sentence embedding]
    C --> D[Tuned Logistic Regression]
    D --> E{Confidence at least 0.90?}
    E -- No --> F[Request clarification]
    E -- Yes --> G{Human-support intent?}
    G -- Yes --> H[Provide referral instructions]
    G -- No --> I[Retrieve predefined response]
```

The direct human-assistance option bypasses classification. Empty input is handled separately.

### Confidence threshold and prototype testing

The threshold of 0.90 was selected from seven evaluated thresholds using 3,641 validation messages. At this threshold, 3,581 predictions met the confidence requirement (98.35% coverage), with no observed incorrect accepted predictions. Sixty messages fell below the threshold.

The prototype appropriately handled 13 of 14 manually constructed functional cases according to the team's assessment of response and action suitability. All nine manual interface checks were successful. A multiple-intent request exposed the limitations of single-label classification. These are preliminary functional findings, not a real-customer usability or reliability study.

## Reviewing and reproducing the project

The notebooks were developed in Google Colab. Their saved outputs can be reviewed directly on GitHub without running the experiments.

To reproduce the workflow in Colab:

1. Open the notebooks in order. For this private repository, download the individual .ipynb files and upload them to Colab if direct opening requires authentication.
2. Run Notebook 01 to explore the dataset and Notebook 02 to regenerate the cleaned training, validation and test CSV files. Mount your own Google Drive when prompted.
3. Use the same project directory in Notebooks 02–04: `/content/drive/MyDrive/Bitext_NLP_Project`. Adapt this path consistently if needed.
4. In Notebook 03, use a GPU runtime for the Qwen experiment and run the environment setup cells. **For a fresh run, skip the optional code cell labelled SAFE RESUME MODE**, which expects previously generated model and result files. Run the model development and evaluation sections in order. The notebook sets `FORCE_RETUNE = True` to repeat the supervised grid searches.
5. For Gemini inference, create a Colab Secret named `GEMINI_API_KEY` and grant the notebook access. Do not store API credentials in the repository. The notebook uses `gemini-3.5-flash-lite`; access to that model and applicable API quota are required. New API calls may incur charges.
6. Complete the final classifier selection/export section of Notebook 03. Notebook 04 requires the saved `models/final_classifier_info.json`, the selected MiniLM classifier file and `data/validation.csv`.
7. Run Notebook 04 to evaluate confidence thresholds, generate the application files (`app.py`, `backend.py`, `responses.json`), launch Streamlit and perform the functional tests. The Colab demonstration uses a temporary Cloudflare tunnel; this is not a permanent deployment. Do not enter sensitive customer information.

The main Python dependencies are listed in [requirements.txt](requirements.txt). The notebooks also contain their own installation commands. The dependency list is not a locked environment; library versions, hardware and external model availability may affect reproduction.

Generated datasets, saved model binaries and intermediate prediction files are not included in this notebook-only submission. They are generated or restored through the notebook workflow. Saved-results resume mode requires the original artifacts and is not a substitute for a fresh run.

## Limitations and responsible use

- Structured dataset templates may not represent real customer conversations; near-duplicate overlap was not systematically assessed.
- The test data had been examined in an earlier project version, limiting the independence of final evaluation.
- Confidence scores are not calibrated. Perfect accepted accuracy on the validation set does not guarantee the same performance on unseen messages.
- The prototype does not support contextual multi-turn inference, reliable multiple-intent classification or live human-agent integration.
- Production deployment would require independent testing, verified response content, secure data handling, access controls and evaluation of processing capacity and operational costs.

## References and resources

- [Bitext Customer Support dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)
- [MiniLM sentence encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Google Gemini API documentation](https://ai.google.dev/gemini-api/docs)
- [Sentence-BERT — Reimers and Gurevych (2019)](https://doi.org/10.18653/v1/D19-1410)
- [Efficient intent detection with dual sentence encoders — Casanueva et al. (2020)](https://doi.org/10.18653/v1/2020.nlp4convai-1.5)

## Project status

Academic prototype developed for NLP coursework. The notebooks provide the implementation and recorded experimental evidence; the application is not a production customer-service system.
