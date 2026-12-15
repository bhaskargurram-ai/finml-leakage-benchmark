"""Builds the blank human-coding workbook for the 26 audited papers. Usage: python3 code/make_human_coding_sheet.py lit human_coding
The workbook contains no machine codes, so the human coder is blind to them."""
import sys, json, numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter
LIT, OUT = sys.argv[1], sys.argv[2]
k = pd.read_csv(f'{LIT}/fulltext_keymap.csv'); s = pd.read_csv(f'{LIT}/fulltext_sample.csv'); s['d'] = s.doi.str.replace('https://doi.org/', '').str.lower(); k['d'] = k.doi.str.lower()
keys = [json.loads(l)['key'] for l in open(f'{LIT}/fulltext_evidence_pass2.jsonl')]
P = k[k.key.isin(keys)].merge(s[['d', 'title']], on='d', how='left').sort_values('key').reset_index(drop=True)
sub = set(np.random.default_rng(20261215).choice(len(P), 10, replace=False))        # random priority subsample of 10
ITEMS = [  # (column, question, allowed values, how to decide, made-up example passage -> code)
 ('eligible', 'Is the main exercise an out-of-sample prediction of asset returns, prices or direction, or a backtest built on one?', ['yes', 'no'],
  'yes if the paper forecasts returns/prices/direction on data not used for fitting, or trades on such forecasts. no for in-sample explanation, risk or volatility only, credit scoring, fraud.',
  '"We forecast next-day S&P 500 direction and evaluate on 2019-2021." -> yes.   "We explain the cross-section of returns in-sample." -> no'),
 ('split', 'How is the sample divided into training and test data?', ['chronological_single_split', 'walk_forward_or_rolling_refit', 'random_or_shuffled_split', 'kfold_cv_on_time_series', 'unclear'],
  'One cut in time with a single fit = chronological_single_split. Model re-estimated as the window moves = walk_forward_or_rolling_refit. Rows assigned at random (e.g. train_test_split with shuffling, "randomly selected 80%") = random_or_shuffled_split. K-fold CV is the evaluation itself, not just tuning inside the training set = kfold_cv_on_time_series. If you cannot tell = unclear.',
  '"The first 80% of observations train the model and the last 20% test it." -> chronological_single_split.   "The model is re-estimated every month on the previous 120 months." -> walk_forward_or_rolling_refit.   "Reported accuracy is the mean over 10 folds." -> kfold_cv_on_time_series'),
 ('preproc_scope', 'Are scaling, feature selection, dimension reduction or decomposition fitted on training data only?', ['fit_on_train_only', 'fit_on_full_sample', 'not_reported'],
  'fit_on_train_only needs an explicit statement. fit_on_full_sample if the text or the order of steps shows the step is done on the whole data set before the split. If the paper is silent, or has no such step, code not_reported. Do not guess from what is usual practice.',
  '"The scaler is fitted on the training set and applied to the test set." -> fit_on_train_only.   "All series were normalised to [0,1]; the data were then split 80/20." -> fit_on_full_sample.   "Data were normalised." (nothing more) -> not_reported'),
 ('two_sided_transform', 'Is a decomposition, filter or smoother applied to the full series before splitting?', ['yes', 'no', 'unclear'],
  'yes for EMD/CEEMDAN, VMD, wavelet denoising, HP filter, Savitzky-Golay, centred moving average, or PCA of the whole series, when applied before the split or with no statement that it is redone inside each training window. no if there is no such step, or it is explicitly done on training data / a trailing window only. unclear if a step exists but its timing cannot be determined.',
  '"The price series is decomposed by CEEMDAN into IMFs, which are then divided into training and test sets." -> yes.   "Features are 5-, 10- and 20-day trailing moving averages." -> no (trailing averages are one-sided)'),
 ('tuning_data', 'Which data are used to choose hyperparameters or the architecture?', ['separate_validation_set_before_test', 'cross_validation_within_train', 'tuned_on_test_or_unclear', 'no_tuning_reported'],
  'separate_validation_set_before_test: a validation block that precedes the test period. cross_validation_within_train: CV using training data only. tuned_on_test_or_unclear: tuning happens but uses the test data, or the paper does not say which data. no_tuning_reported: fixed settings, no search described.',
  '"Hyperparameters were selected by grid search with 5-fold CV on the training set." -> cross_validation_within_train.   "The optimal number of neurons was found by trial and error." (no data named) -> tuned_on_test_or_unclear'),
 ('tuning_detail', 'If tuning_data is tuned_on_test_or_unclear, or a proper validation set exists: do the text or tables show a choice made on test performance?', ['tuned_on_test_confirmed', 'not_described', 'not_applicable'],
  'tuned_on_test_confirmed: the text or a table shows hyperparameters, the number of components, or the reported "best" model chosen by test-set performance (this can happen even when a validation set exists). not_described: tuning took place but the data used are not stated. not_applicable: tuning is properly described and nothing is chosen on the test set, or there is no tuning.',
  '"Table 4 reports test accuracy for 2 to 6 hidden layers; we adopt 4 layers, which performs best." -> tuned_on_test_confirmed.   "Parameters were optimised with Bayesian search." (no data named) -> not_described'),
 ('purge_or_embargo', 'Is a gap, purge or embargo left between training and test (or validation) data to deal with overlapping labels?', ['yes', 'no'],
  'yes only if the paper states that observations are dropped or a gap is left between blocks. Silence = no.',
  '"We drop the five observations before each test block because labels overlap." -> yes'),
 ('execution_lag_or_release_lag_discussed', 'Does the paper discuss when information becomes available (publication lags) or when trades are executed relative to the signal?', ['yes', 'no'],
  'yes if there is any explicit statement about release dates of data, or about trading at the next open/close after the signal. Silence = no.',
  '"Signals computed at the close are traded at the next day\'s open." -> yes'),
 ('n_models_or_configs_compared', 'How many models or configurations have results reported?', None,
  'Count distinct models/configurations whose performance appears in the results tables or figures (include benchmarks that are models, exclude buy-and-hold). Enter an integer, or the word unclear.',
  'Results table lists LSTM, GRU, CNN, SVR, RF, each with two feature sets -> 10'),
 ('multiple_testing_or_snooping_adjustment', 'Is any adjustment made for having tried many models or strategies?', ['yes', 'no'],
  'yes for deflated Sharpe ratio, White reality check, Hansen SPA, model confidence set, Bonferroni/FDR on strategies. Otherwise no.',
  '"We apply the SPA test of Hansen (2005) across all strategies." -> yes'),
 ('forecast_comparison_test', 'Is a formal test used to compare forecast accuracy?', ['yes', 'no'],
  'yes for Diebold-Mariano, Clark-West, Giacomini-White, model confidence set, or similar. A t-test on strategy returns alone is not a forecast-comparison test = no.',
  '"The DM test rejects equal accuracy of LSTM and ARIMA at 1%." -> yes'),
 ('transaction_costs', 'If the paper reports a trading exercise, are transaction costs included?', ['yes', 'no', 'not_applicable'],
  'not_applicable if no trading strategy or backtest is reported. yes if costs are deducted in at least one reported result. no if a strategy is reported with no costs.',
  '"Returns are net of 10 basis points per trade." -> yes.   Accuracy metrics only, no strategy -> not_applicable'),
 ('regime_or_subperiod_analysis', 'Are results reported separately for sub-periods or market states?', ['yes', 'no'],
  'yes if performance is shown for at least two sub-periods, crisis vs normal times, bull vs bear markets, or similar.',
  '"Table 6 reports accuracy before and during COVID-19." -> yes'),
 ('benchmark', 'What is the simplest benchmark the ML models are compared with?', ['historical_average_or_random_walk', 'buy_and_hold', 'other_ml_only', 'none'],
  'Pick the most naive benchmark present. historical_average_or_random_walk: a no-change, mean or random-walk forecast. buy_and_hold: only for trading results. other_ml_only: models are compared only with other ML/statistical models (ARIMA counts here). none: a single model, no comparison. If both a naive forecast and buy-and-hold appear, code historical_average_or_random_walk.',
  '"LSTM is compared with SVR, RF and ARIMA." -> other_ml_only'),
 ('test_period_years', 'How long is the test (out-of-sample) period, in years?', None,
  'Enter a number (one decimal is enough; 250 trading days = 1 year, 12 months = 1). If several, use the main one. If it cannot be worked out, enter unclear.',
  '"Test set: 1 Jan 2019 to 30 Jun 2021" -> 2.5'),
 ('code_or_data_available', 'Do the authors make code or data available?', ['yes', 'no'],
  'yes if there is a link to code or data, or a statement that they are public or in a repository. "Available on request" = no.',
  '"Code is at github.com/..." -> yes.   "Data are available from the authors on reasonable request." -> no')]
H = Font(bold=True, color='FFFFFF'); HF = PatternFill('solid', fgColor='305496'); W = Alignment(wrap_text=True, vertical='top'); T = Side(style='thin', color='BFBFBF'); B = Border(left=T, right=T, top=T, bottom=T)
wb = Workbook(); ws = wb.active; ws.title = 'Instructions'
txt = [('Human coding of the 26 audited papers', True), ('', False),
 ('Purpose. The paper reports an audit of how 26 published articles evaluate their forecasts. So far the articles were coded only by a language-model tool. This sheet lets a person code the same articles independently, so that agreement between the human and the tool can be reported (Cohen\'s kappa, item by item).', False), ('', False),
 ('What you do', True),
 ('1. Open the "Coding" sheet. Each row is one article. Click the DOI link and get the full text (all are open access).', False),
 ('2. Read the data, method and results sections. For each column pick one value from the drop-down list. Two columns take a number.', False),
 ('3. The "Codebook" sheet gives, for every column, the question, the allowed values, the decision rule and a worked example. Keep it open while coding.', False),
 ('4. In "evidence_note" write where you found the deciding passages (section or page). A few words are enough.', False),
 ('5. Put your initials and the date in the last two columns. Save the file under the same name and send it back.', False), ('', False),
 ('Rules that matter', True),
 ('- Code what the paper says, not what you think the authors probably did. If the paper is silent, use the "not reported / unclear / no" value named in the codebook.', False),
 ('- Do NOT look at the machine codes (files fulltext_codes.jsonl and fulltext_evidence_pass2.jsonl in the replication package, or the audit table in the paper) before you finish. The comparison is only valid if your coding is blind.', False),
 ('- Do not discuss individual codes with anyone who has seen the machine codes until you have sent the file.', False),
 ('- One coder per file. If a second person codes too, give them a fresh copy.', False),
 ('- If you cannot obtain a full text, leave the row empty and write "no full text" in evidence_note.', False),
 ('- The examples in the codebook are invented passages, not quotations from the 26 articles.', False), ('', False),
 ('How much time', True),
 ('About 20 to 30 minutes per article, so 9 to 13 hours for all 26. If that is too much, code the 10 rows marked "yes" in the column "priority_10" first (a random draw, seed 20261215). Agreement on 10 articles can be reported, but with a wide confidence interval; all 26 is better.', False), ('', False),
 ('What happens next', True),
 ('Your codes are compared with the tool\'s second-pass codes item by item. The paper will report percent agreement and Cohen\'s kappa per item with the number of articles, whatever the result is. Disagreements are listed, not silently resolved.', False)]
for i, (t, b) in enumerate(txt, 1):
    c = ws.cell(row=i, column=1, value=t); c.alignment = Alignment(wrap_text=True, vertical='top'); c.font = Font(bold=b, size=14 if i == 1 else 11)
ws.column_dimensions['A'].width = 120
cb = wb.create_sheet('Codebook'); heads = ['Column', 'Question', 'Allowed values', 'How to decide', 'Worked example (invented passage -> code)']
for j, h in enumerate(heads, 1): c = cb.cell(row=1, column=j, value=h); c.font = H; c.fill = HF; c.alignment = W; c.border = B
for i, (col, q, vals, rule, ex) in enumerate(ITEMS, 2):
    for j, v in enumerate([col, q, '\n'.join(vals) if vals else 'a number, or the word unclear', rule, ex], 1): c = cb.cell(row=i, column=j, value=v); c.alignment = W; c.border = B
    cb.cell(row=i, column=1).font = Font(bold=True)
for L, w in zip('ABCDE', [28, 42, 38, 70, 70]): cb.column_dimensions[L].width = w
cb.freeze_panes = 'B2'
cd = wb.create_sheet('Coding'); meta = ['key', 'journal', 'year', 'title', 'doi_link', 'priority_10']; cols = meta + [it[0] for it in ITEMS] + ['evidence_note', 'coder_initials', 'date_coded']
for j, h in enumerate(cols, 1): c = cd.cell(row=1, column=j, value=h); c.font = H; c.fill = HF; c.alignment = Alignment(wrap_text=True, vertical='center', text_rotation=0); c.border = B
for i, r in P.iterrows():
    row = [r.key, r.journal, int(r.year), r.title, f'https://doi.org/{r.doi}', 'yes' if i in sub else '']
    for j, v in enumerate(row, 1): c = cd.cell(row=i + 2, column=j, value=v); c.alignment = W; c.border = B
    cd.cell(row=i + 2, column=5).hyperlink = f'https://doi.org/{r.doi}'; cd.cell(row=i + 2, column=5).font = Font(color='0563C1', underline='single')
    for j in range(len(meta) + 1, len(cols) + 1): cd.cell(row=i + 2, column=j).border = B
n = len(P)
for j, it in enumerate(ITEMS, len(meta) + 1):
    L = get_column_letter(j); cd.column_dimensions[L].width = 24
    if it[2]:
        dv = DataValidation(type='list', formula1='"' + ','.join(it[2]) + '"', allow_blank=True, showErrorMessage=True, errorTitle='Not an allowed value', error='Pick a value from the list (see Codebook).'); cd.add_data_validation(dv); dv.add(f'{L}2:{L}{n + 1}')
for L, w in zip('ABCDEF', [9, 22, 7, 60, 38, 11]): cd.column_dimensions[L].width = w
cd.column_dimensions[get_column_letter(len(cols) - 2)].width = 50; cd.freeze_panes = 'E2'; cd.row_dimensions[1].height = 45
wb.save(f'{OUT}/human_coding_sheet_26_papers.xlsx'); print(len(P), sorted(P.key[list(sub)]), max(len(','.join(it[2])) for it in ITEMS if it[2]))
