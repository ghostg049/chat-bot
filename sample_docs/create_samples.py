"""
sample_docs/create_samples.py
------------------------------
Generates two sample PDF documents for testing the RAG chatbot.

HOW TO RUN:
    python sample_docs/create_samples.py

OUTPUT:
    sample_docs/01_artificial_intelligence_overview.pdf
    sample_docs/02_machine_learning_concepts.pdf

These files are pre-filled with real, meaningful AI/ML content that can be
used to test all chatbot scenarios described in the project requirements.
"""

import os
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.units import inch
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER

# Output directory = same folder as this script
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


def build_pdf(filename: str, title: str, sections: list[tuple[str, str]]) -> None:
    """
    Build a PDF with a title and multiple sections.

    Args:
        filename: output filename (e.g. 'report.pdf')
        title:    document title printed on the first page
        sections: list of (section_heading, body_text) tuples
    """
    filepath = os.path.join(OUTPUT_DIR, filename)
    doc = SimpleDocTemplate(
        filepath,
        pagesize=LETTER,
        rightMargin=inch,
        leftMargin=inch,
        topMargin=inch,
        bottomMargin=inch,
    )

    styles = getSampleStyleSheet()

    # Create custom styles
    title_style = styles["Title"]
    heading_style = styles["Heading2"]
    body_style = styles["BodyText"]
    body_style.alignment = TA_JUSTIFY
    body_style.leading = 16     # line spacing

    story = []

    # ── Title page ─────────────────────────────────────────────────────────────
    story.append(Spacer(1, 1 * inch))
    story.append(Paragraph(title, title_style))
    story.append(Spacer(1, 0.3 * inch))
    story.append(Paragraph(
        "Sample Document for RAG Chatbot Testing",
        styles["Italic"],
    ))
    story.append(PageBreak())

    # ── Sections ───────────────────────────────────────────────────────────────
    for heading, body in sections:
        story.append(Paragraph(heading, heading_style))
        story.append(Spacer(1, 0.1 * inch))
        # Split on double-newline to allow multi-paragraph sections
        for para in body.strip().split("\n\n"):
            story.append(Paragraph(para.strip(), body_style))
            story.append(Spacer(1, 0.1 * inch))
        story.append(Spacer(1, 0.2 * inch))

    doc.build(story)
    print(f"[OK] Created: {filepath}")


# ══════════════════════════════════════════════════════════════════════════════
# Document 1: Artificial Intelligence Overview
# ══════════════════════════════════════════════════════════════════════════════

AI_OVERVIEW_SECTIONS = [
    (
        "1. What Is Artificial Intelligence?",
        """Artificial Intelligence (AI) refers to the simulation of human intelligence processes
by machines, especially computer systems. These processes include learning (the acquisition
of information and rules for using it), reasoning (using rules to reach approximate or
definite conclusions), and self-correction.

AI was formally founded as an academic discipline in 1956 at the Dartmouth Conference,
organized by John McCarthy, Marvin Minsky, Nathaniel Rochester, and Claude Shannon.
The term "artificial intelligence" was coined by John McCarthy for this workshop.

Modern AI systems are capable of performing tasks that historically required human
intelligence, such as recognising speech, translating languages, making decisions,
and identifying images.""",
    ),
    (
        "2. Types of Artificial Intelligence",
        """AI is broadly categorised into three types based on capability:

Narrow AI (Weak AI): Systems designed to perform a specific task. Examples include
Apple's Siri, Google Translate, and chess-playing programs. Narrow AI is the only
type of AI that exists today in practical applications.

General AI (Strong AI): A hypothetical system that could perform any intellectual
task that a human being can. General AI does not yet exist; it remains a long-term
research goal.

Superintelligent AI: A theoretical AI that surpasses human intelligence across all
domains. This concept is explored in AI safety research but has not been achieved.""",
    ),
    (
        "3. Key Branches of AI",
        """Machine Learning (ML): A subset of AI that gives computers the ability to learn
from data without being explicitly programmed. Machine learning algorithms build a
model from example data (training data) to make predictions or decisions.

Natural Language Processing (NLP): Enables computers to understand, interpret, and
generate human language. Applications include chatbots, sentiment analysis, and
automatic translation.

Computer Vision: Enables machines to interpret and understand visual information
from images and videos. Used in facial recognition, autonomous vehicles, and
medical image analysis.

Robotics: Combines AI with physical machines to create autonomous robots that can
perceive their environment and take actions to achieve goals.

Expert Systems: AI programs that simulate the decision-making ability of a human
expert in a specific domain, such as medical diagnosis or financial planning.""",
    ),
    (
        "4. Applications of Artificial Intelligence",
        """AI is transforming many industries:

Healthcare: AI systems can diagnose diseases from medical images with accuracy
comparable to human specialists. IBM Watson Oncology assists doctors in cancer
treatment planning. AI is also accelerating drug discovery.

Finance: Banks use AI for fraud detection, credit scoring, and algorithmic trading.
According to a 2023 McKinsey report, AI could add up to 1 trillion US dollars in
annual value to the global banking sector.

Transportation: Self-driving vehicles from Tesla, Waymo, and other companies use
AI to perceive their surroundings and navigate roads safely.

Education: Personalised learning platforms adapt content difficulty based on
individual student performance, improving learning outcomes.

Customer Service: Chatbots powered by large language models handle millions of
customer queries daily, reducing response times and operational costs.""",
    ),
    (
        "5. Advantages of Artificial Intelligence",
        """The key advantages of AI include:

Automation of Repetitive Tasks: AI can handle repetitive, rule-based tasks without
fatigue, freeing humans for creative and strategic work.

24/7 Availability: Unlike humans, AI systems do not require rest and can operate
continuously without performance degradation.

Speed and Accuracy: AI processes large volumes of data far faster than humans and
can make decisions with consistent accuracy when properly trained.

Personalisation: AI enables mass personalisation, such as recommending movies,
products, or news articles tailored to each individual user.

Handling Dangerous Tasks: AI-powered robots can work in environments unsafe for
humans, such as nuclear power plants, deep-sea exploration, and disaster zones.""",
    ),
    (
        "6. Limitations and Ethical Concerns",
        """Despite its promise, AI has significant limitations:

Bias and Fairness: AI models learn from historical data, which may contain societal
biases. For example, facial recognition systems have shown higher error rates for
darker-skinned individuals due to unrepresentative training data.

Lack of Explainability: Many AI models, especially deep neural networks, operate
as 'black boxes' — their decision-making process is difficult for humans to
interpret or audit.

Job Displacement: Automation of tasks by AI may displace certain categories of
workers, requiring society to address workforce retraining.

Data Privacy: AI systems require large amounts of data, raising concerns about
collection, storage, and potential misuse of personal information.

Environmental Cost: Training large AI models consumes substantial computational
resources and electricity. GPT-3's training was estimated to emit approximately
552 tonnes of CO2 equivalent.""",
    ),
    (
        "7. The Future of Artificial Intelligence",
        """Researchers and industry leaders anticipate several developments in AI:

Large Language Models (LLMs): Models like GPT-4, Gemini, and Claude demonstrate
emergent capabilities and are expected to become more capable and efficient.

AI Safety Research: As AI becomes more powerful, ensuring that AI systems behave
safely, reliably, and in alignment with human values becomes critically important.

Multimodal AI: Future AI systems will seamlessly combine text, images, audio, and
video understanding in a single model.

AI in Scientific Discovery: AI is accelerating breakthroughs in protein folding
(AlphaFold), materials science, and climate modelling, potentially compressing
decades of research into years.""",
    ),
]

# ══════════════════════════════════════════════════════════════════════════════
# Document 2: Machine Learning Concepts
# ══════════════════════════════════════════════════════════════════════════════

ML_CONCEPTS_SECTIONS = [
    (
        "1. Introduction to Machine Learning",
        """Machine Learning (ML) is a branch of artificial intelligence that enables computers
to learn from data and improve their performance on tasks without being explicitly
programmed for each scenario.

The term was coined by Arthur Samuel in 1959, who defined it as: "the field of
study that gives computers the ability to learn without being explicitly programmed."

A modern definition by Tom Mitchell (1997) states: "A computer program is said to
learn from experience E with respect to some class of tasks T and performance
measure P, if its performance at tasks in T, as measured by P, improves with
experience E." """,
    ),
    (
        "2. Supervised Learning",
        """Supervised learning is the most common type of machine learning. The algorithm
is trained on labelled data — pairs of input features and the correct output label.

The goal is to learn a function that maps inputs to outputs accurately enough
to generalise to new, unseen examples.

Common Supervised Learning Algorithms:

Linear Regression: Predicts a continuous numerical output (e.g., house prices)
by fitting a straight line through training data.

Logistic Regression: Predicts the probability of a binary outcome (e.g., spam
or not spam).

Decision Trees: Make decisions by splitting data on feature thresholds. Easy to
interpret but prone to overfitting on small datasets.

Random Forests: An ensemble of decision trees that reduces overfitting by
combining many trees' predictions.

Support Vector Machines (SVM): Find the hyperplane that best separates classes
in high-dimensional space.

Neural Networks: Composed of layers of interconnected nodes (neurons) that learn
complex patterns. Deep neural networks with many layers are the foundation of
modern AI breakthroughs.""",
    ),
    (
        "3. Unsupervised Learning",
        """Unsupervised learning trains on unlabelled data. The algorithm discovers
hidden structure in the data without explicit guidance.

Key Unsupervised Learning Techniques:

K-Means Clustering: Groups data points into K clusters based on feature similarity.
The algorithm assigns each point to the nearest cluster centre (centroid) and
iteratively updates centroids until convergence.

Hierarchical Clustering: Builds a tree of clusters without needing to specify K
in advance. Useful for exploring data at different levels of granularity.

Principal Component Analysis (PCA): A dimensionality reduction technique that
transforms data into a smaller number of uncorrelated components while preserving
maximum variance. Widely used for visualisation and noise reduction.

Autoencoders: Neural networks that learn to compress data into a lower-dimensional
representation (encoding) and then reconstruct the original data (decoding).
Used for anomaly detection and image denoising.""",
    ),
    (
        "4. Reinforcement Learning",
        """Reinforcement Learning (RL) trains an agent to take actions in an environment
to maximise a cumulative reward signal. Unlike supervised learning, there are no
labelled examples — the agent learns by trial and error.

Key Concepts:

Agent: The learning system that takes actions.
Environment: The world in which the agent operates.
State: A representation of the current situation.
Action: A choice made by the agent.
Reward: Feedback signal indicating how good the action was.
Policy: The strategy the agent uses to decide actions.

Famous RL Achievements:
- AlphaGo (2016): Defeated world champion Lee Sedol at the board game Go.
- AlphaZero (2017): Mastered chess, shogi, and Go from scratch in hours.
- OpenAI Five (2019): Defeated professional Dota 2 players.
- ChatGPT: Uses Reinforcement Learning from Human Feedback (RLHF) to align
  responses with human preferences.""",
    ),
    (
        "5. Neural Networks and Deep Learning",
        """A neural network is a computational model loosely inspired by the structure
of the human brain. It consists of:

Input Layer: Receives raw data features.
Hidden Layers: Intermediate layers that learn increasingly abstract representations.
Output Layer: Produces the final prediction.

Each connection between neurons has a weight. During training, the backpropagation
algorithm computes how much each weight contributed to the error and adjusts them
using gradient descent.

Deep Learning refers to neural networks with many hidden layers (deep architectures).
These networks can automatically learn features from raw data without manual
feature engineering.

Key Deep Learning Architectures:

Convolutional Neural Networks (CNNs): Specialised for processing grid-like data
(images). Use convolutional filters to detect local features such as edges and textures.

Recurrent Neural Networks (RNNs): Process sequential data by maintaining a hidden
state that captures information from previous time steps. Used for text and speech.

Transformers: The architecture behind large language models (GPT, BERT, Gemini).
Use self-attention mechanisms to process entire sequences simultaneously, enabling
parallelisation and learning of long-range dependencies.""",
    ),
    (
        "6. Model Evaluation Metrics",
        """Choosing the right metric is critical for evaluating ML models:

Classification Metrics:
- Accuracy: Fraction of correct predictions. Misleading on imbalanced datasets.
- Precision: Of all positive predictions, what fraction is truly positive?
- Recall (Sensitivity): Of all actual positives, what fraction did the model find?
- F1 Score: Harmonic mean of precision and recall. Balanced metric for imbalanced classes.
- ROC-AUC: Area under the Receiver Operating Characteristic curve. Measures
  discrimination ability across all classification thresholds.

Regression Metrics:
- Mean Absolute Error (MAE): Average absolute difference between predictions and actuals.
- Mean Squared Error (MSE): Penalises large errors more than MAE.
- Root Mean Squared Error (RMSE): Square root of MSE; same units as the target.
- R² (Coefficient of Determination): Proportion of variance in the target explained
  by the model. R² = 1 is a perfect fit; R² = 0 means the model is no better than
  predicting the mean.""",
    ),
    (
        "7. Overfitting and Regularisation",
        """Overfitting occurs when a model performs very well on training data but
poorly on unseen test data. It has essentially memorised the training examples
rather than learning generalisable patterns.

Signs of Overfitting:
- Training accuracy is much higher than validation accuracy.
- The validation loss starts increasing while training loss continues to decrease.

Techniques to Prevent Overfitting:

Regularisation (L1 / L2): Adds a penalty term to the loss function proportional to
the magnitude of model weights, discouraging large weight values.

Dropout: Randomly "drops" (deactivates) a fraction of neurons during each training
step. Forces the network to learn redundant representations.

Early Stopping: Monitors validation performance and stops training when it begins
to deteriorate.

Data Augmentation: Artificially expands the training dataset by applying
transformations (flips, rotations, crops) to existing examples.

Cross-Validation: Evaluates the model on multiple different train/test splits to
get a more reliable estimate of generalisation performance.""",
    ),
    (
        "8. Introduction to Large Language Models (LLMs)",
        """Large Language Models (LLMs) are transformer-based neural networks trained on
massive text corpora to predict and generate natural language.

Key LLMs:
- GPT-4 (OpenAI, 2023): Used in ChatGPT and Microsoft Copilot.
- Gemini (Google DeepMind, 2023): Powers Google's AI products.
- LLaMA (Meta, 2023): Open-weights model enabling research and custom deployment.
- Claude (Anthropic, 2023): Designed with a focus on safety and helpfulness.

How LLMs Work:
LLMs are trained using next-token prediction: given a sequence of tokens (words or
sub-words), predict the next token. By training on terabytes of text, the model
learns grammar, facts, reasoning patterns, and conversational ability.

Prompt Engineering is the practice of crafting effective input prompts to elicit
desired outputs from LLMs. Techniques include few-shot examples, chain-of-thought
prompting, and role assignment.

Retrieval-Augmented Generation (RAG) enhances LLMs by providing relevant documents
at inference time, reducing hallucination and enabling answers grounded in specific
source material.""",
    ),
]


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Generating sample PDF documents…\n")

    build_pdf(
        filename="01_artificial_intelligence_overview.pdf",
        title="Artificial Intelligence: A Comprehensive Overview",
        sections=AI_OVERVIEW_SECTIONS,
    )

    build_pdf(
        filename="02_machine_learning_concepts.pdf",
        title="Machine Learning: Core Concepts and Algorithms",
        sections=ML_CONCEPTS_SECTIONS,
    )

    print(
        "\n[DONE] Upload these PDFs to the RAG chatbot and try the sample "
        "questions in README.md to evaluate the system."
    )
