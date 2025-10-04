# Import shared modules
from nlp_helpers.common_imports import *

# Text processing
import re
import unicodedata
from bs4 import BeautifulSoup  # For HTML tag removal

# import basic NLTK libraries
import nltk
from nltk.corpus import stopwords

# Ensure NLTK resources are downloaded
nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')

def remove_html_tags(text: str) -> str:
    """Remove HTML tags from text."""
    return BeautifulSoup(text, "html.parser").get_text()

def normalize_unicode(text: str) -> str:
    """Normalize unicode characters."""
    return unicodedata.normalize("NFKC", text)

def normalize_text(text: str) -> str:
	"""
	Normalize text by removing HTML tags, normalizing unicode, lowercasing,
	removing URLs/emails, replacing common dashes with space,
	removing numbers and keeping alphabetic.

	Args:
		text (str): The text to normalize.

	Returns:
		str: The normalized text.
	"""
	# Punctuation removval
	url_re 		= re.compile(r'https?://\S+|www\.\S+')
	email_re 	= re.compile(r'\S+@\S+')
	num_re 		= re.compile(r'\d+')

	# 0) safe cast
	text = "" if pd.isna(text) else str(text)

	# 1) remove HTML, normalize unicode
	text = remove_html_tags(text)
	text = normalize_unicode(text)

	# 2) lower + remove urls/emails
	text = text.lower()
	text = url_re.sub(" ", text)
	text = email_re.sub(" ", text)

	# 3) replace common dashes with space (so words don’t glue)
	text = text.replace("—", " ").replace("–", " ").replace("-", " ")

	# 4) remove numbers
	text = num_re.sub(" ", text)

	return text

def preprocess_text(
	text: str,
	stop_words: Optional[List[str]] = None):
	"""
	Preprocess text by removing HTML tags, normalizing unicode, converting to lowercase,
	replacing common dashes, removing numbers, and tokenizing while removing stopwords.

	Parameters:
	----------
	text : str
		The input text to preprocess.
	stop_words : Optional[List[str]], optional
		List of additional stopwords to add, by default None.

	Returns:
	-------
	str
		The preprocessed text.
	"""
	# 1) Normalize text
	text = normalize_text(text)

	# 2) tokenize then remove stopwords & keep alphabetic tokens only
	tokens = word_tokenize(text)
	tokens = [tok for tok in tokens if tok.isalpha() and tok not in stop_words]

	# 6) collapse whitespace
	return " ".join(tokens)

def preprocess_text_columns(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    language: str = 'english',
    add_stop_words: Optional[List[str]] = None
) -> pd.DataFrame:
	"""
	Preprocess specified text columns in a DataFrame.

	Steps:
	- Convert text to lowercase
	- Remove numbers, punctuation, and HTML tags
	- Remove stopwords
	- Tokenize and normalize text

	Parameters:
	----------
	df : pd.DataFrame
		The input DataFrame containing text data.
	columns : Optional[List[str]]
		List of columns to preprocess. If None, preprocess all text columns.
	language : str
		Language for stopword removal (default: 'english').
	add_stop_words : Optional[List[str]]
		Additional stopwords to remove.

	Returns:
	-------
	pd.DataFrame
		DataFrame with preprocessed text.

	Example:
	-------
	>>> data = pd.DataFrame({'text': ['Hello <b>world</b>!', 'Python is great.']})
	>>> preprocess_text(data, columns=['text'])
	"""
	# Apply preprocessing to the specified column
	logging.info("Starting text preprocessing...")

	# Select columns to preprocess
	if columns is None:
		columns = df.select_dtypes(include=['object']).columns.tolist()

	# Add stop_words
	stop_words = stopwords.words(language)
	if add_stop_words:
		stop_words.extend(add_stop_words)

	# Apply preprocessing to all specified columns
	for col in columns:
		df[col] = df[col].apply(lambda x: preprocess_text(x, stop_words=stop_words))

	logging.info("Finished preprocessing.")
	return df


def analyze_words(all_words: List[str], subset: List[str], top_k: int=10):
    """
    Analyze words by filtering those with frequencies below a threshold, calculate frequency,
    and create a comparison table.

    Parameters:
    ----------
    all_words : List[str]
        The list of all words in the dataset.
    subset : List[str]
        The list of words to analyze.
    top_k : int, optional
        The number of top words to analyze and plot, by default 10.

    Returns:
    -------
    pd.DataFrame
        A DataFrame containing the comparison table of words.
    """
    # Calculate the frequency distribution
    freq_all = FreqDist(all_words)
    freq_subset = FreqDist(subset)

    # Get the top `k` from the filter frequency distribution
    top_words = freq_subset.most_common(top_k)

    # Create the table with the required data
    table_data = []
    for word, count in top_words:
        total_count = freq_all[word]
        pct = count / total_count * 100 if total_count > 0 else 0
        table_data.append([word, count, total_count, round(pct,1)])

    # Create a DataFrame for the table
    cols = ['Words', 'Filter', 'Total', '%']
    comparison_table = pd.DataFrame(data=table_data, columns=cols)

    # Return the comparison table
    return comparison_table
