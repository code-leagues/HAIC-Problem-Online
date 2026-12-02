# ShieldTriage

Triage (synthetic) customer support tickets for a payments app. One ticket can describe several issues at once, so you predict **five yes/no labels** for every ticket.

- **Targets:** five binary columns (`1` = the issue applies to the ticket, `0` = it does not). A ticket can have no label, one label, or several.
- **Prediction time:** the moment the ticket is received. Every feature below is known at that point.
- **What to submit:** a **0/1 label** for each of the five columns (not probabilities).

## Files

| File | Contents |
|---|---|
| `train.csv` | 8,000 tickets with the five targets and a `group_id` |
| `test.csv` | 4,000 tickets, same columns but no targets and no `group_id` |
| `sample_submission.csv` | Example of the submission format (every label = 0) |
| `Baseline.ipynb` | Step-by-step starter notebook (load, split, model, evaluate, submit); needs pandas and scikit-learn |

## Columns

`ticket_id` is only an ID. Do not use it as a feature.

`group_id` is only in `train.csv`. It marks tickets that belong to the same scam wave, attack template, or user cohort. See [Important: groups](#important-groups) below.

| Column | Type | Meaning | Range / values in the data |
|---|---|---|---|
| `ticket_id` | string | Ticket ID | `TKT_00001` – `TKT_12000` |
| `group_id` | int | Campaign / cohort the ticket belongs to (**train only**) | 400 groups, 9 – 62 tickets each |
| `channel` | category | Where the ticket came in | `in_app_chat`, `email_ticket`, `dispute_form`, `sms_reply` |
| `account_age_days` | int | Age of the customer account in days | 1 – 5000 |
| `prior_tickets` | int | Number of earlier tickets from this customer | 0 – 28 |
| `message_text` | text | What the customer wrote, 1 to 4 sentences (email tickets also have a subject line, greeting and signature; dispute forms may start with a category) | 39 – 431 characters |

There are no missing values in any column.

## Targets

| Target | Meaning | Share of train tickets |
|---|---|---|
| `active_account_takeover` | Unauthorized login, recovery email or phone changed, MFA reset abuse, or session hijacking | 5.0% |
| `social_engineering_phish` | Fake support agent, phishing link, or someone asking for a one-time code outside the app | 7.3% |
| `unauthorized_payment` | A payment, card charge, or transfer the customer did not approve | 11.8% |
| `merchant_chargeback_dispute` | A real purchase where the goods did not arrive, the refund is missing, or the service was bad | 22.6% |
| `self_inflicted_auth_lockout` | The customer is locked out by their own doing (forgotten password, lost 2FA device, KYC hold) with no attacker involved | 29.8% |

About 28% of tickets have no label at all (promo confusion, subscription renewals, general feedback). About 4% have more than one label, for example a phishing message that leads to a takeover and then a stolen payment.

## Things to watch out for

- Angry words such as "scam", "fraud" or "hacked" appear on tickets with and without those labels. Many real takeover and phishing reports are calm and politely written.
- Both a real in-app 2FA prompt and a fake agent asking for a 6-digit code mention a code, but only the second is `social_engineering_phish`.
- Some messages are vague, and some wording is shared by tickets with different labels. Perfect scores are not possible.

## Important: groups

The test tickets come from **groups that never appear in `train.csv`**. Each group has its own wording, merchants, fake domains, writing style, and mix of issues. A model that only memorises train phrasing will score worse on test than on a normal random validation split.

To get a validation score that matches the test score, split your validation data **by `group_id`** (for example with `GroupKFold` or `GroupShuffleSplit` from scikit-learn). `group_id` is not available in `test.csv`, so do not use it as a model feature.

## Metric

**Macro F1** over the five target columns (higher is better). For each column, F1 is computed from the true labels and your 0/1 predictions, and the five F1 scores are averaged with equal weight. Rare labels count as much as common ones.

```
F1 = 2 * precision * recall / (precision + recall)
score = mean of F1 over the 5 target columns
```

In scikit-learn: `f1_score(y_true, y_pred, average="macro")`. If a column has no predicted and no true positives, its F1 is counted as 0.

The starter notebook scores about 0.6 Macro F1 on a group-based validation split.

## Submission format

A CSV with exactly this header and one row for every `ticket_id` in `test.csv`:

```
ticket_id,active_account_takeover,social_engineering_phish,unauthorized_payment,merchant_chargeback_dispute,self_inflicted_auth_lockout
```

Every label must be `0` or `1`. No blanks, NaN, or extra columns. Row order does not matter.

## Quick start

Put `Baseline.ipynb` in the same folder as `train.csv`, `test.csv` and `sample_submission.csv`, then run the cells from top to bottom. It prints the validation Macro F1 (on 20% of the training groups) and writes `submission.csv`. If your files are in another folder, change `root_dir` in the "load data" cell.

## Rules

- You may use any open-source library or model, for example scikit-learn, XGBoost, LightGBM, PyTorch, or pretrained text models (such as sentence embeddings or a transformer) that are free to download.
- Your model must output 0/1 labels for all five columns. Most models give probabilities first, so choose the cut-off for each label yourself. The default of 0.5 is often not the best choice for rare labels.
- Learn only from `train.csv`. No outside labelled data.
- Do not use `ticket_id` or row position as a feature.
- Fit all preprocessing, thresholds and model choices on training data only. Use test features only for the final predictions.
