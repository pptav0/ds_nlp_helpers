# Import shared modules
from nlp_helpers.common_imports import *

def plot_boxplot(data:pd.DataFrame, digits:int=3, figsize:tuple=(12,4)):
	"""
    Create a boxplot for each data column and print rounded descriptive statistics.

    Parameters
    ----------
    data : pd.DataFrame
        Input dataframe with numeric columns.
    digits : int, default 3
        Number of decimal places for descriptive statistics.
    figsize : tuple, default (12, 4)
        Figure size for the subplot layout.
    """
	# get data Columns
	cols = data.columns.tolist()

	# create the subplots
	fig, axes = plt.subplots(nrows=1, ncols=len(cols), figsize=figsize)
	fig.tight_layout(pad=5)

	# iterate through each column
	for i,col in enumerate(cols):
		sns.boxplot(data=data[col], ax=axes[i], fill=False, gap=0.1)

	# print descriptive statistics
	display(data.describe().round(digits))
	print()

	# show the plot
	plt.show()
