# NLP Helpers

The `nlp_helpers` module provides a collection of reusable utilities for natural language processing (NLP) tasks. These include text preprocessing, exploratory data analysis (EDA), visualization, topic modeling, and emotion analysis.

---

## Folder Structure

```plaintext
nlp_helpers/
│
├── __init__.py               # Makes the folder a Python package
├── clean_data.py             # Text preprocessing and analysis functions
├── plots_eda.py              # Visualization utilities for exploratory data analysis
├── emotion_analysis.py       # Functions for analyzing and visualizing emotion distributions
├── topic_modeling.py         # BERTopic wrapper for topic modeling
├── common_imports.py         # Shared imports and configurations
│
└── utils/                    # Utility functions (if needed)
    ├── __init__.py
    └── common.py             # Common utilities (e.g., logging, file I/O)
```

---

## Modules Overview

### `clean_data.py`
- **Purpose**: Provides functions for text preprocessing, including normalization, tokenization, and stopword removal.
- **Key Functions**:
  - `normalize_text`: Removes HTML tags, normalizes Unicode, and cleans text.
  - `preprocess_text`: Tokenizes text and removes stopwords.
  - `preprocess_text_columns`: Applies preprocessing to specific DataFrame columns.

### `plots_eda.py`
- **Purpose**: Contains utilities for creating visualizations to explore data distributions.
- **Key Functions**:
  - `plot_boxplot`: Generates boxplots for numeric columns and displays descriptive statistics.

### `emotion_analysis.py`
- **Purpose**: Analyzes and visualizes emotion distributions in datasets.
- **Key Functions**:
  - `emotion_distribution`: Computes emotion counts and percentages for groups.
  - `plot_emotion_grouped`: Creates bar plots for emotion counts and percentages.

### `topic_modeling.py`
- **Purpose**: Implements a wrapper around BERTopic for topic modeling.
- **Key Features**:
  - Fits and transforms text data to discover topics.
  - Provides utilities for summarizing topics and generating visualizations (e.g., bar charts, heatmaps).

### `common_imports.py`
- **Purpose**: Centralizes shared imports and configurations for consistency across modules.

---

## Testing
The testing suite is currently under development.

---

## Usage
This module is designed to be imported into other NLP projects. For example:
```python
from nlp_helpers.clean_data import preprocess_text_columns
from nlp_helpers.plots_eda import plot_boxplot
from nlp_helpers.emotion_analysis import emotion_distribution
```

---

## License
This project is licensed under the MIT License. See the `LICENSE` file for details.
