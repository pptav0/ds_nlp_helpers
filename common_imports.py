# nlp_helpers/common_imports.py

# logging
import logging
logging.basicConfig(level=logging.INFO)

# Type hints
from typing import Optional, Tuple, List, Iterable, Dict
from tqdm import tqdm

# import data libraries
import numpy as np
import pandas as pd

# NLTK libraries
from nltk.tokenize import word_tokenize
from nltk.probability import FreqDist

# import visualization
import matplotlib.pyplot as plt
import seaborn as sns
