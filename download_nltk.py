import nltk
# Note: If this fails, NLTK has already downloaded and placed it.
nltk.download('punkt')

# We will try to load it manually to force NLTK to recognize the path
nltk.data.find('tokenizers/punkt/english.pickle') 

# Exit Python console
exit()