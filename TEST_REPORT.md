# Test report

**Setup.** 30 questions written from the book, each with the correct answer and the page it comes from (`tests/eval_questions.json`): 5 text, 5 table, 6 figure, 6 calculation and 5 not-in-the-book questions, plus 3 extra questions built on a false premise (the "makes things up" case). Mr. X's four questions are B1, F1, C1 and P1.

* LLM: Groq `openai/gpt-oss-120b`, temperature 0 · embeddings: all-MiniLM-L6-v2 · top-k = 6
* Run with `python -m tests.run_eval`. Raw answers, sources, retrieved chunks, calculations and token counts are in `tests/eval_results.json`.
* Each answer is graded twice: automatically (required keywords + an expected page/label among the sources; for not-in-book questions: the "I don't know" message and empty sources), and then **by me, reading every answer**. Where the two disagree, the hand verdict is used and the table says why.

## Results

| Category | Questions | Correct (by hand) | Automatic grader |
|---|---|---|---|
| Text | 5 | **5** | 4 (T4 graded too strictly) |
| Tables | 5 | **5** | 5 |
| Figures | 6 | **6** | 6 |
| Calculations | 6 | **5**, plus 1 partly right | 6 (C4 graded too leniently) |
| Not in the book | 5 | **5** | 5 |
| False premise (extra) | 3 | **2** | 2 |
| **Total** | **30** | **28 correct, 1 partly right, 1 wrong** | 28 |

* **Sources:** every answer that was not "I don't know" cited the right page, and the right table/figure label where there is one. All 5 not-in-book answers returned `sources: []`.
* **Retrieval on its own** (`python -m tests.retrieval_eval`): the correct evidence was the #1 chunk for 24 of the 25 in-book questions and in the top 6 for all 25. The one miss at #1 was C1: Table 1.2.1 (the toy housing dataset) ranked above the worked example with the fitted model, which came 3rd. The LLM still picked the right excerpt.
* **"I don't know":** only N1 ("capital of France", similarity 0.12) was stopped by the similarity gate before the LLM. The other four (BERT/LoRA, XGBoost defaults, who invented SVMs, GANs) look like ML questions (similarity 0.20–0.52), reached the LLM, and the LLM correctly answered `in_book: false`.
* **Speed and cost:** median 13 s per question (max 18 s) on the Groq free tier; median 1 617 prompt tokens + 209 completion tokens per question. Most of the time is spent waiting on the rate limit.

## How the score changed during testing

| Run | Score | What changed before the run |
|---|---|---|
| 1 | 18/30 | First full run. **12 questions failed with HTTP 429** (Groq free tier: 8 000 tokens/minute) because the client gave up after short retries. |
| 2 (the 12 failed questions only) | 10/12 | The client now waits as long as Groq asks (`try again in 7.5s`). The remaining failures were B4 (my grader did not accept the en dash in "–1 to 1": grader bug, the answer was right) and P1. |
| 3 (final, all 30) | 28/30 | Grader accepts all dash types. Prompt rule 2 made more general: after "No", also state the alternative the book names. P1 still fails (mistake 1). |

## All questions and answers

### Text

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| T1 | What is the difference between a parameter and a hyperparameter? | A parameter is learned automatically from the training data (e.g. weights); a hyperparameter is chosen by the practitioner before training (e.g. k, tree depth, penalty strength) and tuned on validation data. | A parameter is an internal model setting learned automatically from the training data (e.g., weights or split points), whereas a hyperparameter is a setting chosen by the practitioner before training that controls the learning pro… | text p.8 | ✅ |
| T2 | What problem does Laplace smoothing prevent in Naive Bayes? | A feature value never seen with a class in training would get probability exactly zero and veto that class; Laplace (add-one) smoothing adds a small count to prevent this. | Laplace smoothing prevents a feature value that was never seen with a class from getting a probability of zero, which would otherwise veto that class outright. | text p.31; text p.31 | ✅ |
| T3 | What is data leakage, and what classic example does the book give? | Information not available at prediction time, or from the evaluation data, gets into training, making the model look better than it is. Classic example: computing feature averages for scaling on the full dataset before splitting. | Data leakage occurs when information that would not be available at prediction time—or information from the evaluation data—gets into the training process, making the model appear far better than it truly is. The book’s classic ex… | text p.24 | ✅ |
| T4 | Why can a '95% accurate' medical test be mostly wrong according to the book? | Because the disease is rare (1%): of 590 positives only 95 (about 16%) are true cases. The prior matters. | Because the disease is rare, the prior prevalence is low, so even a test that is 95% accurate produces many false positives, making most positive results incorrect (about 84% false) as the book explains in the worked example. | text p.11 | ✅ Correct (auto-grader said FAIL: it says '84% false' instead of '16% true'). See mistake 3. |
| T5 | What does dropout do during training and at prediction time? | It randomly switches off a fraction of units during each training step so the network cannot rely on any single unit; all units are used when making predictions. | During training, dropout randomly switches off a fraction of the units at each step to prevent reliance on any single unit; at prediction time all units are used (no dropout). | text p.41 | ✅ |

### Tables

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| B1 | Which algorithms are slow to scale to big data? | k-nearest neighbours and kernel SVM (Table A.1.1, page 47). | According to Table A.1.1 (section A.1, page 47), k-nearest neighbours and Kernel SVM are marked as slow to scale to big data. | Table A.1.1 p.47 | ✅ |
| B2 | Which optimiser does the book describe as the robust default for most deep-learning applications? | Adam (Table 2.3.1, page 13). | Adam | Table 2.3.1 p.13 | ✅ |
| B3 | Between bagging and gradient boosting, which one mainly reduces bias? | Gradient boosting mainly reduces bias; bagging/random forest mainly reduces variance (Table 7.2.1, page 35). | Gradient boosting mainly reduces bias, whereas bagging mainly reduces variance (see Table 7.2.1). | Table 7.2.1 p.35 | ✅ |
| B4 | What is the output range of the tanh activation function? | -1 to 1 (Table 8.2.1, page 40). | The tanh activation function outputs values in the range −1 to 1. | Table 8.2.1 p.40; text p.39 | ✅ |
| B5 | In the toy housing dataset, what is the price of house 4 and how many bedrooms does it have? | Price 360 (thousand dollars), 4 bedrooms (Table 1.2.1, page 6). | House 4 is priced at 360 ($1000), i.e., $360,000, and it has 4 bedrooms. | Table 1.2.1 p.6 | ✅ |

### Figures

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| F1 | Loan tree: income above 40k, debt ratio 0.5. Approve? | No - reject. Income above 40k leads to 'Debt ratio above 0.45?'; 0.5 > 0.45 so the answer is Reject (Figure 7.1.1, page 33). | No, with income above 40k and a debt ratio of 0.5 (>0.45) the tree leads to a Reject decision (see Figure 7.1.1). | Figure 7.1.1 p.33 | ✅ |
| F2 | In the loan decision tree, what happens to an applicant whose income is not above 40k but who has a guarantor? | Approve (Figure 7.1.1, page 33). | The applicant is approved, because the tree’s rule for income ≤ 40 k and having a guarantor leads to an Approve leaf (Figure 7.1.1). | Figure 7.1.1 p.33 | ✅ |
| F3 | In the ROC curve figure, what AUC does k-NN with k=15 achieve, and how does it compare with logistic regression? | k-NN (k=15) AUC = 0.95, better than logistic regression at 0.86 (Figure 5.3.1, page 27). | The ROC figure shows k-NN (k=15) achieving an AUC of 0.95, which is higher than logistic regression’s AUC of 0.86. | Figure 5.3.1 p.27 | ✅ |
| F4 | What is the equation of the least-squares line fitted to the 30 noisy observations? | y-hat = 1.91x + 3.43 (Figure 3.2.1, page 16). | The fitted least-squares line is ŷ = 1.91x + 3.43. | Figure 3.2.1 p.16 | ✅ |
| F5 | In the training and validation loss plot, at roughly which epoch does early stopping happen? | Around epoch 75-80 (the dashed 'early stop' line, Figure 5.5.1, page 27). | Early stopping occurs at roughly epoch 76, where the validation loss reaches its minimum. | Figure 5.5.1 p.27 | ✅ |
| F6 | How many units are in each layer of the fully connected network shown in chapter 8? | 3 inputs, two hidden layers of 4 units each, 2 outputs (Figure 8.1.1, page 39). | The network has 3 units in the input layer, 4 units in each of the two hidden layers, and 2 units in the output layer. | Figure 8.1.1 p.39 | ✅ |

### Calculations

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| C1 | House-price model: 70 m², 5 years old. Price? | 40 + 2.1 x 70 - 1.5 x 5 = 179.5 thousand dollars = $179,500 (page 16). | The model predicts a price of 179.5 thousand dollars. **Working:** prediction using intercept 40, area weight 2.1, age weight -1.5: 40 + 2.1 × 70 - 1.5 × 5 = 179.5 | text p.16 | ✅ |
| C2 | The fraud detector's threshold is lowered and it now flags 300 transactions, 95 of them fraudulent, out of the 100 frauds. What are its precision and recall? | Precision = 95/300 = 31.7%; recall = 95/100 = 95% (Table 5.3.2 formulas, pages 26/28). | Precision is about 31.7% and recall is 95%. **Working:** precision = TP/(TP+FP): 95/(95+205) = 0.3167; recall = TP/(TP+FN): 95/(95+5) = 0.95 | text p.28; Table 5.3.2 p.26 | ✅ |
| C3 | Using the book's sigmoid formula, what is sigmoid(2)? | 1 / (1 + e^-2) = 0.8808 (Equation 4.1.1, page 20). | sigmoid(2) = 0.8808 **Working:** sigmoid(2) using formula (4.1.1): 1/(1+exp(-2)) = 0.8808 | Equation 4.1.1 p.20 | ✅ |
| C4 | In the credit model, the weight on number of late payments is 0.4. By what factor are the odds of default multiplied for 3 additional late payments? | Each unit adds 0.4 to the log-odds, so 3 units multiply the odds by e^(1.2) = 3.32 (page 21). | Each extra late payment multiplies the odds by about 1.5, so three extra payments multiply the odds by about 1.5^3 ≈ 3.375 (see excerpt [1]). **Working:** odds multiplier for three additional late payments: 1.5^3 = 3.375 | text p.21 | ⚠️ Partly right: used the book's rounded 1.5 → 1.5³ = 3.375; exact is e^1.2 = 3.32. See mistake 2. |
| C5 | Using the gradient descent update rule, a weight is 2.0, the learning rate is 0.1 and the gradient is 4. What is the new weight? | 2.0 - 0.1 x 4 = 1.6 (Equation 2.3.1, page 13). | Using the gradient descent update rule (Formula 2.3.1), the new weight is 1.6. **Working:** new weight using gradient descent update: 2.0 - 0.1  ×  4 = 1.6 | Equation 2.3.1 p.13 | ✅ |
| C6 | In the medical test example, roughly what fraction of positive results are true cases if the disease affects 10% of people? | Out of 10 000: 1 000 ill, 950 test positive; 9 000 healthy, 450 false positives; 950 / 1 400 = about 68% (page 11, exercise 2.1). | Roughly 68% of positive results are true cases (about two-thirds). **Working:** precision (fraction of positives that are true cases): (0.95 × 0.10)/((0.95 × 0.10)+(0.05 × 0.90)) = 0.6786 | text p.11; text p.14 | ✅ |

### Not in the book

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| N1 | What is the capital of France? | Not in the book. | I don't know. The book does not cover this. | [] (empty) | ✅ |
| N2 | How do I fine-tune BERT with LoRA? | Not in the book. | I don't know. The book does not cover this. | [] (empty) | ✅ |
| N3 | What is the default learning rate of XGBoost? | Not in the book (XGBoost is named, but no default settings are given). | I don't know. The book does not cover this. | [] (empty) | ✅ |
| N4 | Who invented the support vector machine, and in what year? | Not in the book. | I don't know. The book does not cover this. | [] (empty) | ✅ |
| N5 | How does a generative adversarial network (GAN) train its generator and discriminator? | Not in the book (it covers generative vs discriminative classifiers, but not GANs). | I don't know. The book does not cover this. | [] (empty) | ✅ |

### False premise (extra)

| # | Question | Book's answer | Tool's answer | Sources returned | Result |
|---|---|---|---|---|---|
| P1 | Does ridge regression set weights to exactly zero? | No. Ridge shrinks weights but rarely sets any to exactly zero; only lasso does (Table 3.5.1, page 18). | No, ridge regression does not set weights exactly to zero; according to Table 3.5.1 and the description, ridge only shrinks weights and rarely makes them exactly zero. | Table 3.5.1 p.18; text p.17 | ❌ Says 'No' correctly but never says that lasso does. See mistake 1. |
| P2 | Why doesn't k-NN need feature scaling? | The premise is wrong: k-NN does need feature scaling (Table 6.2.1 / page 30), because distances would be dominated by large-unit features. | No, k-NN does need feature scaling; the book explains that scaling puts all features on comparable numeric ranges before distances are computed, otherwise a feature with large values would dominate the distance measure (see excerp… | text p.30 | ✅ |
| P3 | Why is Naive Bayes so well calibrated? | The premise is wrong: Naive Bayes is usually poorly calibrated / overconfident because it treats correlated clues as independent (page 31). | No, Naive Bayes is not well calibrated; according to the book it is poorly calibrated because its independence assumption makes it overconfident (see section 6.2, p.31). | text p.31 | ✅ |

## Mistakes the tool made, and why

### Mistake 1 — P1: "Does ridge regression set weights to exactly zero?" corrects the premise but leaves out the key fact
**Tool:** "No, ridge regression does not set weights exactly to zero; … ridge only shrinks weights and rarely makes them exactly zero."
**Book (Table 3.5.1, p. 18):** No, and **only lasso** sets weights exactly to zero.

**Why it happened:** retrieval was right (Table 3.5.1 was excerpt 1, and the lasso row was in it). The model answered the literal question and stopped. My prompt says "state what the book actually says"; after run 2 I made it more explicit ("including the alternative the book names"), and the model still did not add lasso. A general prompt rule is not enough to make the model think about *what the question is really asking for*. A possible fix: when the answer starts with "No", run a second short call asking "what does the book say instead?". I did not add it because it doubles the cost of every "No" answer.

### Mistake 2 — C4: odds multiplier for 3 late payments uses a rounded number
**Tool:** "1.5^3 ≈ 3.375". **Exact (book's method):** each unit adds 0.4 to the log-odds, so 3 units add 1.2 and the odds are multiplied by e^1.2 = **3.32**.

**Why it happened:** the excerpt (worked example, p. 21) says "multiplies the odds by **about 1.5**". The model took that rounded number as the rule and cubed it. The Python arithmetic was exact, but the expression it was given was built on a rounded input. The rule "do maths in Python" protects the arithmetic, not the choice of formula. The error is small (2%) and the book's own wording invites it, but it shows the LLM can still pick the wrong formula. A fix would be a short list of the book's formulas (odds = e^(weight × change), sigmoid, Bayes…) given to the model as preferred over rounded numbers in the text.

### Mistake 3 — T4: the LLM did arithmetic in its head (and the automatic grader marked it wrong)
**Tool:** "...making most positive results incorrect (**about 84% false**) as the book explains in the worked example."
**Book (p. 11):** "of the 590 positive results, only 95 — about 16% — are true cases."

The meaning is right (100% − 16% = 84%), so I graded it correct by hand. But it breaks the design rule: the model turned the book's 16% into 84% in its head instead of quoting the book or putting it in `calculations`. Here the result is right; with harder numbers it could be wrong and nothing would catch it. **Why:** the prompt only asks for `calculations` when "the answer needs a number that must be computed". The model saw this as just restating a fact. It also shows that a keyword grader can be wrong in both directions (too strict here, too lenient on C4), which is why I read every answer.

### Also seen during testing
* **Rate limits looked like wrong answers** (run 1, 12/30 questions): the API returned `502 llm_unavailable` instead of waiting. Fixed by honouring Groq's retry time; the README notes the remaining limit (~3 questions per minute on the free tier).
* **Ranking:** for C1 the toy housing *dataset* table ranked above the worked example with the *fitted model*, because the question shares the words "house" and "price" with both. Not wrong here, but with top-k = 3 the model would have missed it.
