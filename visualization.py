# Import shared modules
from nlp_helpers.common_imports import *

# Wordcloud
from wordcloud import WordCloud


def plot_top_words(all_words: List[str], dataset_name: str, top_k: int=10):
	"""
	Find the frequency distribution of words and plot the top K words along with a wordcloud.

	Parameters:
	----------
	all_words : List[str]
		The list of all words in the dataset.
	dataset_name : str
		The name of the dataset.
	top_k : int, optional
		The number of top words to plot, by default 10
	"""
	# Calculate frequency distribution
	freq_dist = FreqDist(all_words)

	# Get the top `k` most common words
	top_words = freq_dist.most_common(top_k)

	# Separate words and their frequencies for plotting
	words, counts = zip(*top_words)

	# Create a figure with two subplots: bar plot and wordcloud
	fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1, 1.5]})

	# Bar plot for top `k` words
	sns.barplot(x=counts, y=words, ax=axes[0], palette="viridis", legend=False)
	axes[0].set_title(f"Top {top_k} Words in {dataset_name} Reviews", fontsize=16)
	axes[0].set_xlabel("Frequency", fontsize=14)
	axes[0].set_ylabel("Words", fontsize=14)

	# Annotate the bars with the frequency counts
	for i, count in enumerate(counts):
		axes[0].text(count + 0.5, i, str(count), color='black', va='center', fontsize=10)

	# Wordcloud for all words
	wordcloud = WordCloud(
		width=450, height=500,
		background_color='white').generate(' '.join(all_words))
	axes[1].imshow(wordcloud, interpolation='bilinear')
	axes[1].axis('off')
	axes[1].set_title("Wordcloud", fontsize=16)

	# Adjust layout and show the plot
	plt.tight_layout()
	plt.show()

	return plt
