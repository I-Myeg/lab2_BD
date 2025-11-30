from pyspark import SparkConf, SparkContext
import re
import nltk
from nltk.corpus import stopwords
import pymorphy3


def ensure_dependencies():
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)


def clean_text(line: str) -> str:
    if not line:
        return ""
    line = line.lower().replace("ё", "е")
    line = re.sub(r"[^а-я\s]+", " ", line)
    line = re.sub(r"\s+", " ", line)
    return line.strip()


def tokenize(line: str):
    if not line:
        return []
    return [w for w in line.split() if len(w) >= 3]


def lemmatize_partition(words_iter):
    morph = pymorphy3.MorphAnalyzer()
    for word in words_iter:
        try:
            yield morph.parse(word)[0].normal_form
        except Exception:
            yield word


def main():
    ensure_dependencies()
    ru_stopwords = set(stopwords.words("russian"))

    conf = (
        SparkConf()
        .setAppName("TextAnalysis")
        .setMaster("local[*]")
        .set("spark.driver.memory", "2g")
        .set("spark.executor.memory", "2g")
        .set("spark.sql.shuffle.partitions", "4")
    )

    sc = SparkContext(conf=conf)

    raw_lines = sc.textFile("Бедные люди.txt")

    cleaned = raw_lines.map(clean_text).filter(lambda x: x)

    words = cleaned.flatMap(tokenize)

    bc_stopwords = sc.broadcast(ru_stopwords)
    words_cleaned = words.filter(lambda w: w not in bc_stopwords.value)

    words_cleaned.cache()

    print("\n50 самых частых слов:\n")
    word_counts = words_cleaned.map(lambda w: (w, 1)).reduceByKey(lambda a, b: a + b)
    for w, c in word_counts.sortBy(lambda x: -x[1]).take(50):
        print(f"{w:20s} {c}")

    print("\n50 самых редких слов:\n")
    for w, c in word_counts.sortBy(lambda x: x[1]).take(50):
        print(f"{w:20s} {c}")

    lemmas = words_cleaned.mapPartitions(lemmatize_partition)
    lemmas.cache()

    lemma_counts = lemmas.map(lambda l: (l, 1)).reduceByKey(lambda a, b: a + b)

    print("\n50 самых частых лемм:\n")
    for l, c in lemma_counts.sortBy(lambda x: -x[1]).take(50):
        print(f"{l:20s} {c}")

    print("\n50 самых редких лемм:\n")
    for l, c in lemma_counts.sortBy(lambda x: x[1]).take(50):
        print(f"{l:20s} {c}")

    sc.stop()

if __name__ == "__main__":
    main()
