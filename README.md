<picture><source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.svg"><img src="docs/banner-light.svg" width="100%" alt="Fake News Detection"></picture>

Paste in a news article and four machine learning models each vote on whether it reads as fake or real.

**Built with** Python, scikit-learn, pandas, Jupyter

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kushalsh4h/fake-news-detection/blob/main/Fake_News_Detection_using_machine_learning.ipynb) &nbsp; [Read the study guide (PDF)](Fake_News_Detection_Study_Guide.pdf)

## Results

| Model | Accuracy |
|---|---|
| Decision Tree | 99.53% |
| Gradient Boosting | 99.45% |
| Logistic Regression | 98.78% |
| Random Forest | 98.70% |

Tested on 11,220 articles the models had not seen. The split is random, so the numbers move slightly between runs.

### What 99% really means

The models learn writing style, not facts.

- **The source gives it away.** 99.8% of the real articles mention "Reuters", against 1.4% of the fake ones. Removing that word only lowered Logistic Regression from 98.63% to 98.12%, so other style clues remain.
- **The data is narrow.** It is mostly US politics from about 2015 to 2018. Expect lower accuracy on other news.
- **It is not a fact-checker.** It cannot tell whether a claim is true.

## How it works

1. **Label and merge** the fake and real articles, keeping only the article text.
2. **Clean** the text: lowercase it, then strip links, punctuation and words with digits.
3. **Split** it into 33,658 training and 11,220 test articles.
4. **Convert** words to numbers with TF-IDF, fitted on the training text only.
5. **Train** the four models and compare them on the test set.

## Dataset

Two files, `Fake.csv` (23,481 articles) and `True.csv` (21,417 articles), which appear to be the ISOT Fake News dataset. They are not included in this repo.

## Run it

**In Colab:** open the notebook with the badge above and run this in a new cell at the top to fetch the data:

```python
!git clone https://github.com/kapilsinghnegi/Fake-News-Detection.git
%cd /content/Fake-News-Detection
!unzip -o Datasets/datasets.zip -d Datasets
!find Datasets -name "*.csv" -exec cp {} . \;
```

Then choose **Runtime → Run all**. The last cell asks for an article and prints each model's verdict.

**On your computer:**

```bash
git clone https://github.com/kushalsh4h/fake-news-detection.git
cd fake-news-detection
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
# put Fake.csv and True.csv in this folder
jupyter notebook Fake_News_Detection_using_machine_learning.ipynb
```

<details>
<summary><b>Known issues in the notebook</b></summary>

<br>

- The Decision Tree report prints Logistic Regression's results. It should use `pred_dt`, not `pred_lr`.
- `wordopt()` has a bytes replacement, `b''`, that should be `''`.
- `train_test_split` has no `random_state`, so results change on each run.
- Source markers such as "Reuters" are left in the text.

</details>

## Team and credits

Kushal Shah, Varun Pitale and Kanishk Modi. Based on the open-source [Fake-News-Detection](https://github.com/kapilsinghnegi/Fake-News-Detection) notebook by kapilsinghnegi.
